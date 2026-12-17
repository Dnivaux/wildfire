import * as api from "./api";
import { bus } from "./bus";
import type { Detections, DetectorStatus, Init, LidarTile, SegImageResp, SegObject, SegVideoResult, ServerHealth, Settings, VegResp, VideoJob } from "./types";
import { bearing, clamp, distKm, el, localToT, n0, n1, tToLocal } from "./util";
import { BAND, FLAME_MIN, MIN_FPS, WINDOW_S, analyseWindow, estimateFps, windowFrames, type SpecWindow } from "./spectral";

interface Env { init: Init; getT: () => number }
/** Observation = ce qui est visible à un instant donné (distincte des sorties de modèle de propagation). */
interface Obs { id: string; t: number; source: "yolo" | "sam3.1" | "segmentation" | "thermique" | "spectre RGB"; cls: string; conf: number; box: [number, number, number, number]; frameW: number; frameH: number; areaFrac?: number }
/** Analyse d'une image thermique : part de pixels chauds (palette vert à blanc), boîte englobante, masque pour l'affichage. */
interface ThermFrame { t: number; g: Uint8Array; w: number; h: number; hot: number; veryHot: number; box: [number, number, number, number] | null; mask: HTMLCanvasElement }
interface Geo { level: "none" | "direction"; usable: boolean; az?: number; reason: string }

const THERM_COLOR = "#ffb000", SPEC_COLOR = "#e05cff";
const COLORS: Record<string, string> = { fire: "#ff6a3d", smoke: "#9fb4c7", forest: "#4ade80", hotspot: THERM_COLOR };
/** Point chaud thermique = zone chaude COMPACTE : entre 0,2 % et 5 % de l'image. La caméra étale sa palette entre le plus
 *  froid et le plus chaud de la scène : avec un feu, seules les flammes atteignent le haut de la palette ; sans feu, un
 *  grand pan de sol chauffé par le soleil l'atteint (FLAME 2 : médiane 1,9 % avec feu, 16 % sans feu ; python/eval_flame2.py). */
const HOT_MIN = 0.002, HOT_MAX = 0.05;
const isHot = (f: { hot: number }) => f.hot >= HOT_MIN && f.hot <= HOT_MAX;
/** nom d'une vidéo thermique (FLAME 2 : flame2_pair6_ir.mp4 ; sinon « thermal », « thermique », « IR ») */
const IR_NAME = /(^|[\s_.-])(ir|thermal|thermique|lwir)([\s_.-]|$)/i;
const colorOf = (c: string) => COLORS[c.toLowerCase()] ?? "#5aa9ff";
const isEvent = (c: string) => ["fire", "smoke", "hotspot"].includes(c.toLowerCase());
/** vigie Pyronear du SDIS 77 dans la forêt de Fontainebleau (jeu de test python/test_data.py fontainebleau) */
const AUGAS = { lat: 48.4249, lon: 2.709, fov: 60 };
const FOREST_FUELS = new Set([1, 2, 3, 4, 5, 9]);   // conifères, feuillus, mixtes, peupleraie (grille BD Forêt de la zone)

const DEFAULT_URL = "http://127.0.0.1:8765";
const V = {
  kind: "" as "" | "video" | "image", name: "", url: "", duration: 0,
  startLocal: "", interval: 1, conf: 0.25, iou: 0.5, alertK: 3, alertN: 5, alertConf: 0.35,
  prompts: "fire, smoke", samEvery: 0.5, samMax: 160, withVeg: true, showVeg: true, obsFilter: "all" as "all" | "events" | "forest",
  veg: null as VegResp | null, lidar: null as LidarTile[] | null, lidarErr: "",
  yolo: [] as { t: number; d: Detections }[], sam: null as null | { res: SegVideoResult | null; img: SegImageResp | null },
  cam: { known: false, lon: 2.5585, lat: 48.3835, az: 70, fov: 60, id: "" },
  dmin: 1, dmax: 15, geoConf: 0.4, selected: "",
  settings: { server_url: DEFAULT_URL, token: "", python: "" } as Settings,
  health: null as ServerHealth | null, status: null as DetectorStatus | null,
  running: false, cancel: false, gen: 0,
  ir: null as null | { name: string; url: string; frames: ThermFrame[] }, hotThr: 160, irBig: false,
  fps: 25, fpsMeasured: false, spec: null as null | SpecWindow[], showSpec: true,
};

export function initVideoView(root: HTMLElement, env: Env) {
  const { init } = env;
  V.startLocal = tToLocal(env.getT());
  const cams = init.cameras.map((c) => ({ c, d: distKm(init.grid_point[0], init.grid_point[1], c.lon, c.lat) })).sort((a, b) => a.d - b.d).slice(0, 40);

  root.innerHTML = `
  <aside class="side" id="v-left">
    <h2>Détection vidéo</h2>
    <p class="note">Modèle 1 du projet : feu, fumée et forêt visibles à l'instant de l'image, avec heure et confiance.</p>
    <h3>Source</h3>
    <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap"><button class="btn" id="v-pick">Choisir une vidéo ou une image</button><input type="file" id="v-file" accept="video/*,image/*" multiple hidden></div>
    <p class="note" id="v-name">aucun fichier</p>
    <div class="row wide"><label>Début (heure locale)</label><input type="datetime-local" id="v-start" value="${V.startLocal}"></div>
    <p class="note">Jeux de test : <code>data/test/fontainebleau</code> (vigie de la Croix d'Augas, caméra et azimut renseignés automatiquement), <code>data/test/figlib</code> (instant d'allumage connu) et <code>data/test/flame2</code> (RGB et thermique : sélectionnez les deux fichiers ensemble) et <code>data/test/visifire</code> (caméra fixe, 10-15 images/s : analyse spectrale RGB). Voir <code>python/test_data.py</code>.</p>
    <h3>Thermique (optionnel)</h3>
    <div style="display:flex;gap:8px;flex-wrap:wrap"><button class="btn small" id="v-ir-pick" disabled>Ajouter la vidéo thermique</button><input type="file" id="v-ir-file" accept="video/*" hidden><button class="btn small" id="v-ir-run" disabled>Analyser le thermique</button></div>
    <p class="note" id="v-ir-name">Canal infrarouge filmé en même temps que la vidéo RGB (drone à double caméra) : il voit les flammes sous la fumée et la canopée.</p>
    <div class="row"><label>Seuil « chaud »</label><input type="range" id="v-hot" min="96" max="250" step="2" value="${V.hotThr}"><output id="v-hot-o"></output></div>
    <h3>Analyse spectrale RGB (sans serveur)</h3>
    <p class="note">Une vidéo classique n'a que trois bandes du visible (rouge, vert, bleu) : ni infrarouge ni température. On mesure la <b>couleur</b> de chaque pixel et son <b>spectre dans le temps</b> : une flamme scintille entre 1,5 et 12 Hz. Caméra fixe, au moins ${MIN_FPS} images/s.</p>
    <div class="row"><label>Images/s</label><div style="grid-column:2/4;display:flex;gap:6px;align-items:center"><input type="number" id="v-fps" min="1" max="120" step="0.01" value="${V.fps}" style="width:72px"><button class="btn small" id="v-fps-est" disabled>Mesurer</button></div></div>
    <p class="note" id="v-fps-note"></p>
    <button class="btn primary" id="v-run-spec" disabled>Analyser le spectre RGB</button>
    <h3>SAM 3.1 (serveur GPU)</h3>
    <div id="v-health"><p class="note">Non connecté. Lancer <code>python python/server/firewatch_server.py</code> puis tester.</p></div>
    <div style="display:flex;gap:8px;flex-wrap:wrap;margin:6px 0"><button class="btn small" id="v-test">Tester la connexion</button></div>
    <div class="row wide"><label>Invites texte</label><input type="text" id="v-prompts" value="${V.prompts}"></div>
    <label class="toggle"><input type="checkbox" id="v-withveg" ${V.withVeg ? "checked" : ""}><span class="sw"></span><span class="lab">Détecter aussi la forêt<br><span class="sub">segmentation de scène ADE20K, mêmes images</span></span></label>
    <div class="row"><label>1 image toutes les</label><input type="range" id="v-samint" min="0.25" max="10" step="0.25" value="${V.samEvery}"><output id="v-samint-o"></output></div>
    <p class="note">SAM 3.1 confirme un objet sur plusieurs images consécutives : un échantillonnage dense détecte plus tôt (test FIgLib : rien à 1 image / 8 min, fumée à +6 min avec 1 image / min).</p>
    <button class="btn primary" id="v-run-sam" disabled>Détecter feu, fumée et forêt</button>
    <details><summary>Adresse et jeton du serveur</summary>
      <div class="row wide"><label>Adresse</label><input type="text" id="v-url" value="${V.settings.server_url}" placeholder="http://adresse-du-pc:8765"></div>
      <div class="row wide"><label>Jeton</label><input type="password" id="v-token" value="" placeholder="FIREWATCH_TOKEN"></div>
      <button class="btn small" id="v-save">Enregistrer</button>
    </details>
    <h3>YOLO (local, CPU)</h3>
    <p class="note" id="v-model">Recherche du modèle</p>
    <button class="btn primary" id="v-run-yolo" disabled>Analyser avec YOLO</button>
    <details><summary>Réglages YOLO et modèle</summary>
      <div class="row"><label>Confiance min.</label><input type="range" id="v-conf" min="0.05" max="0.9" step="0.01" value="${V.conf}"><output id="v-conf-o"></output></div>
      <div class="row"><label>Seuil IoU (NMS)</label><input type="range" id="v-iou" min="0.1" max="0.9" step="0.05" value="${V.iou}"><output id="v-iou-o"></output></div>
      <div class="row"><label>1 image toutes les</label><input type="range" id="v-int" min="0.25" max="10" step="0.25" value="${V.interval}"><output id="v-int-o"></output></div>
      <button class="btn small" id="v-import">Importer un .onnx</button><input type="file" id="v-import-f" accept=".onnx" hidden>
    </details>
    <div class="progress" id="v-prog" hidden><i></i></div><p class="note" id="v-status"></p>
    <h3>Caméra</h3>
    <label class="toggle"><input type="checkbox" id="v-cam-known"><span class="sw"></span><span class="lab">Position et visée connues<br><span class="sub">nécessaire pour passer de l'image à la carte</span></span></label>
    <div id="v-cam-box" style="opacity:.45;pointer-events:none">
      <div class="row wide"><label>Caméra</label><select id="v-cam-sel"><option value="">position saisie</option><option value="augas">Vigie Croix d'Augas (Pyronear)</option>${cams.map((x) => `<option value="${x.c.id}">#${x.c.id} · ${n1(x.d)} km${x.c.direction != null ? ` · ${n0(x.c.direction)}°` : ""}</option>`).join("")}</select></div>
      <div class="row wide"><label>Latitude</label><input type="number" id="v-lat" step="0.0001" value="${V.cam.lat}"></div>
      <div class="row wide"><label>Longitude</label><input type="number" id="v-lon" step="0.0001" value="${V.cam.lon}"></div>
      <div class="row wide"><label>Azimut (°)</label><input type="number" id="v-az" step="1" min="0" max="359" value="${V.cam.az}"></div>
      <div class="row wide"><label>Champ horizontal (°)</label><input type="number" id="v-fov" step="1" min="10" max="180" value="${V.cam.fov}"></div>
    </div>
  </aside>

  <section class="stagewrap">
    <div class="stage" id="v-stage"><div class="empty" id="v-empty"><b>Déposez une vidéo ou une photo</b> (ou une vidéo RGB et sa vidéo thermique)<br>SAM 3.1 segmente le feu et la fumée par texte, un modèle de scène (ADE20K) mesure la forêt et la végétation, sur le serveur GPU ; YOLO détecte feu et fumée localement. Masques et boîtes se superposent à l'image.</div></div>
    <canvas id="vtimeline"></canvas>
  </section>

  <aside class="side" id="v-right">
    <h3>Alertes</h3>
    <div class="row"><label>Persistance</label><div style="grid-column:2/4;display:flex;gap:6px;align-items:center"><input type="number" id="v-ak" min="1" max="10" value="${V.alertK}" style="width:48px"> sur <input type="number" id="v-an" min="1" max="20" value="${V.alertN}" style="width:48px"> images</div></div>
    <div class="row"><label>Confiance alerte</label><input type="range" id="v-ac" min="0.1" max="0.9" step="0.01" value="${V.alertConf}"><output id="v-ac-o"></output></div>
    <div id="v-alerts"></div>
    <h3>Observations</h3>
    <div class="seg" id="v-of" style="margin-bottom:6px"><button data-f="all" class="on">toutes</button><button data-f="events">feu et fumée</button><button data-f="forest">forêt</button></div>
    <div id="v-obs"></div>
    <div style="display:flex;gap:8px;margin-top:8px;flex-wrap:wrap"><button class="btn small" id="v-exp-json">Exporter JSON</button><button class="btn small" id="v-exp-csv">Exporter CSV</button></div>
    <p class="note" id="v-exp-msg"></p>
    <h3>Analyse spectrale RGB</h3>
    <div id="v-spec"></div>
    <h3>Forêt et végétation</h3>
    <div id="v-veg"></div>
    <h3>De l'image à la carte</h3>
    <p class="note">Une détection ne donne qu'une <b>direction</b> : la distance est inconnue, elle n'est jamais traitée comme un front précis. Elle n'alimente la prévision que si la caméra est connue et la confiance suffisante.</p>
    <div class="row"><label>Confiance min.</label><input type="range" id="v-gc" min="0.2" max="0.9" step="0.01" value="${V.geoConf}"><output id="v-gc-o"></output></div>
    <div class="row"><label>Distance (km)</label><div style="grid-column:2/4;display:flex;gap:6px;align-items:center"><input type="number" id="v-d0" min="0.1" step="0.5" value="${V.dmin}" style="width:58px"> à <input type="number" id="v-d1" min="0.5" step="0.5" value="${V.dmax}" style="width:58px"></div></div>
    <div id="v-geo"></div>
    <button class="btn primary" id="v-forecast" disabled>Prévoir à 1, 3 et 6 h</button>
  </aside>`;

  const q = <T extends HTMLElement>(id: string) => root.querySelector(`#${id}`) as T;
  const stage = q("v-stage"), tlc = q<HTMLCanvasElement>("vtimeline");
  let media: HTMLVideoElement | HTMLImageElement | null = null;
  let ovc: HTMLCanvasElement | null = null;
  const maskCache = new Map<string, HTMLCanvasElement | "loading">();

  // ------------------------------------------------------------ réglages serveur et modèle
  api.getSettings().then((s) => { V.settings = { ...s, server_url: s.server_url?.trim() || DEFAULT_URL }; q<HTMLInputElement>("v-url").value = V.settings.server_url; q<HTMLInputElement>("v-token").value = s.token; q("v-test").click(); });   // test automatique au démarrage
  const showModel = (s: DetectorStatus) => {
    V.status = s;
    q("v-model").innerHTML = s.loaded ? `<span class="good">●</span> <b>${s.name}</b> · entrée ${s.input[1]}×${s.input[0]} · classes : ${s.classes.join(", ")}${s.card?.metrics_val ? `<br>mAP50 ${s.card.metrics_val.map50.toFixed(2)} · précision ${s.card.metrics_val.precision.toFixed(2)} · rappel ${s.card.metrics_val.recall.toFixed(2)} (${s.card.dataset?.train_images ?? "?"} images)` : ""}${s.card?.warning ? `<br><span class="mid">${s.card.warning}</span>` : ""}`
      : `<span class="bad">●</span> Aucun modèle. Placez un <code>.onnx</code> dans <code>models/</code> ou importez-le (export : <code>python/export_onnx.py</code>).`;
    updateButtons();
  };
  api.detectorStatus().then(showModel).catch((e) => (q("v-model").textContent = String(e)));
  q("v-import").onclick = () => q<HTMLInputElement>("v-import-f").click();
  q<HTMLInputElement>("v-import-f").onchange = async (e) => {
    const f = (e.target as HTMLInputElement).files?.[0]; if (!f) return;
    q("v-model").innerHTML = `<span class="spin"></span>chargement du modèle…`;
    try { showModel(await api.importModel(f.name, toB64(await f.arrayBuffer()))); } catch (err) { q("v-model").innerHTML = `<span class="bad">${String(err)}</span>`; }
  };
  const readSettings = (): Settings => ({ ...V.settings, server_url: q<HTMLInputElement>("v-url").value.trim() || DEFAULT_URL, token: q<HTMLInputElement>("v-token").value });
  q("v-save").onclick = async () => { V.settings = readSettings(); await api.saveSettings(V.settings); q("v-health").innerHTML = `<p class="note good">Réglages enregistrés.</p>`; };
  q("v-test").onclick = async () => {
    V.settings = readSettings(); q("v-health").innerHTML = `<span class="spin"></span>connexion…`;
    try {
      const h = await api.remote<ServerHealth>("GET", V.settings, "/health"); V.health = h;
      const mod = h.models as Record<string, unknown>;
      q("v-health").innerHTML = `<table><tr><td>Moteur</td><td class="num"><b>${h.backend}</b>${h.backend === "mock" ? ` <span class="badge ember">masques factices</span>` : ""}</td></tr>
        <tr><td>GPU</td><td class="num">${h.cuda ? h.gpu : `<span class="bad">aucun (CUDA)</span>`}</td></tr><tr><td>Authentification</td><td class="num">${h.auth ? "jeton" : `<span class="mid">aucune</span>`}</td></tr>
        <tr><td>SAM 3 image · SAM 3.1 vidéo</td><td class="num">${mod.sam3_image ? "oui" : "non"} · ${mod.sam3_1_video ? "oui" : "non"}</td></tr></table>`;
      bus.setServerChip(true, `SAM 3.1 : ${h.backend === "mock" ? "simulé" : h.gpu ?? "CPU"}`);
    } catch (e) { V.health = null; q("v-health").innerHTML = `<p class="note bad">${String((e as Error)?.message ?? e)}</p>`; bus.setServerChip(false, "SAM 3.1 : injoignable"); }
    updateButtons();
  };

  // ------------------------------------------------------------ réglages
  const bindRange = (id: string, key: "conf" | "iou" | "interval" | "samEvery" | "alertConf" | "geoConf" | "hotThr", fmt: (v: number) => string, after?: () => void) => {
    const i = q<HTMLInputElement>(id), o = q(`${id}-o`); const upd = () => { (V[key] as number) = Number(i.value); o.textContent = fmt(Number(i.value)); }; i.oninput = () => { upd(); after?.(); }; upd();
  };
  bindRange("v-conf", "conf", (v) => v.toFixed(2), () => refresh());
  bindRange("v-iou", "iou", (v) => v.toFixed(2));
  bindRange("v-int", "interval", (v) => `${v} s`);
  bindRange("v-samint", "samEvery", (v) => `${v} s`);
  bindRange("v-ac", "alertConf", (v) => v.toFixed(2), () => refresh());
  bindRange("v-gc", "geoConf", (v) => v.toFixed(2), () => refresh());
  bindRange("v-hot", "hotThr", (v) => `${n0((v / 255) * 100)} %`, () => { V.ir?.frames.forEach((f) => Object.assign(f, thermStats(f))); refresh(); });
  q<HTMLInputElement>("v-ak").onchange = (e) => { V.alertK = Number((e.target as HTMLInputElement).value); refresh(); };
  q<HTMLInputElement>("v-an").onchange = (e) => { V.alertN = Number((e.target as HTMLInputElement).value); refresh(); };
  q<HTMLInputElement>("v-d0").onchange = (e) => { V.dmin = Number((e.target as HTMLInputElement).value); };
  q<HTMLInputElement>("v-d1").onchange = (e) => { V.dmax = Number((e.target as HTMLInputElement).value); };
  q<HTMLInputElement>("v-prompts").onchange = (e) => { V.prompts = (e.target as HTMLInputElement).value; };
  q<HTMLInputElement>("v-withveg").onchange = (e) => { V.withVeg = (e.target as HTMLInputElement).checked; };
  root.querySelectorAll<HTMLButtonElement>("#v-of button").forEach((b) => (b.onclick = () => { V.obsFilter = b.dataset.f as typeof V.obsFilter; root.querySelectorAll("#v-of button").forEach((x) => x.classList.toggle("on", x === b)); refresh(); }));
  api.vegetationLidar().then((r) => { V.lidar = r.tiles; refresh(); }).catch((e) => { V.lidarErr = String((e as Error)?.message ?? e); refresh(); });
  q<HTMLInputElement>("v-start").onchange = (e) => { V.startLocal = (e.target as HTMLInputElement).value; refresh(); };
  const camBox = q("v-cam-box");
  q<HTMLInputElement>("v-cam-known").onchange = (e) => { V.cam.known = (e.target as HTMLInputElement).checked; camBox.style.opacity = V.cam.known ? "1" : ".45"; camBox.style.pointerEvents = V.cam.known ? "auto" : "none"; refresh(); };
  const camField = (id: string, key: "lat" | "lon" | "az" | "fov") => { q<HTMLInputElement>(id).onchange = (e) => { V.cam[key] = Number((e.target as HTMLInputElement).value); refresh(); }; };
  camField("v-lat", "lat"); camField("v-lon", "lon"); camField("v-az", "az"); camField("v-fov", "fov");
  const setCam = (lat: number, lon: number, az: number, fov?: number) => {
    Object.assign(V.cam, { known: true, lat, lon, az, ...(fov ? { fov } : {}) });
    q<HTMLInputElement>("v-cam-known").checked = true; camBox.style.opacity = "1"; camBox.style.pointerEvents = "auto";
    q<HTMLInputElement>("v-lat").value = String(lat); q<HTMLInputElement>("v-lon").value = String(lon); q<HTMLInputElement>("v-az").value = String(az); q<HTMLInputElement>("v-fov").value = String(V.cam.fov);
    refresh();
  };
  q<HTMLSelectElement>("v-cam-sel").onchange = (e) => {
    if ((e.target as HTMLSelectElement).value === "augas") { setCam(AUGAS.lat, AUGAS.lon, V.cam.az, AUGAS.fov); return; }
    const c = init.cameras.find((x) => String(x.id) === (e.target as HTMLSelectElement).value); if (!c) return;
    V.cam.lat = c.lat; V.cam.lon = c.lon; V.cam.az = Math.round(c.direction ?? bearing(c.lon, c.lat, init.grid_point[0], init.grid_point[1]));
    q<HTMLInputElement>("v-lat").value = String(V.cam.lat); q<HTMLInputElement>("v-lon").value = String(V.cam.lon); q<HTMLInputElement>("v-az").value = String(V.cam.az); refresh();
  };

  // ------------------------------------------------------------ média
  q("v-pick").onclick = () => q<HTMLInputElement>("v-file").click();
  q<HTMLInputElement>("v-file").onchange = (e) => { const i = e.target as HTMLInputElement; pickFiles([...(i.files ?? [])]); i.value = ""; };
  q("v-ir-pick").onclick = () => q<HTMLInputElement>("v-ir-file").click();
  q<HTMLInputElement>("v-ir-file").onchange = (e) => { const i = e.target as HTMLInputElement; const f = i.files?.[0]; if (f) loadThermal(f); i.value = ""; };
  stage.addEventListener("dragover", (e) => e.preventDefault());
  stage.addEventListener("drop", (e) => { e.preventDefault(); pickFiles([...(e.dataTransfer?.files ?? [])]); });

  /** Un fichier : vidéo ou image (ou vidéo thermique si une vidéo RGB est déjà chargée). Deux fichiers : RGB + thermique. */
  function pickFiles(fs: File[]) {
    if (!fs.length) return;
    const ir = fs.length > 1 ? fs.find((f) => IR_NAME.test(f.name)) : V.kind === "video" && IR_NAME.test(fs[0].name) ? fs[0] : undefined;
    const main = fs.find((f) => f !== ir);
    if (main) loadMedia(main);
    if (ir) { if (main && media instanceof HTMLVideoElement) media.addEventListener("loadedmetadata", () => loadThermal(ir), { once: true }); else loadThermal(ir); }
  }

  function loadMedia(f: File) {
    if (V.url) URL.revokeObjectURL(V.url);
    V.gen++; V.running = false; V.cancel = false; setStatus("");   // une analyse en cours sur le média précédent est abandonnée
    clearThermal(); V.spec = null; V.fpsMeasured = false; q("v-fps-note").textContent = "";
    V.url = URL.createObjectURL(f); V.name = f.name; V.yolo = []; V.sam = null; V.veg = null; V.selected = ""; maskCache.clear();
    const aug = /croix[-_]augas[-_](?:azimut[-_])?0*(\d+)/i.exec(f.name);
    if (aug) { setCam(AUGAS.lat, AUGAS.lon, Number(aug[1]), AUGAS.fov); q<HTMLSelectElement>("v-cam-sel").value = "augas"; }
    stage.querySelectorAll("video,img,canvas.ov,.badge-alert,#v-empty").forEach((n) => n.remove());
    ovc = el("canvas", "ov"); ovc.className = "ov";
    if (f.type.startsWith("video")) {
      const v = document.createElement("video"); v.src = V.url; v.controls = true; v.muted = true; v.playsInline = true; V.kind = "video"; media = v;
      v.onloadedmetadata = () => { V.duration = v.duration; q("v-name").textContent = `${f.name} · ${n1(v.duration)} s · ${v.videoWidth}×${v.videoHeight}`; updateButtons(); layoutOverlay(); drawAll(); void measureFps(); };
      v.ontimeupdate = () => { syncIr(); drawAll(); }; v.onseeked = () => { syncIr(true); drawAll(); };
      v.addEventListener("pause", () => syncIr(true));
      v.addEventListener("play", function loop() { syncIr(); if (!v.paused && !v.ended) { drawAll(); requestAnimationFrame(loop); } });
    } else {
      const i = new Image(); i.src = V.url; V.kind = "image"; V.duration = 0; media = i;
      i.onload = () => { q("v-name").textContent = `${f.name} · ${i.naturalWidth}×${i.naturalHeight}`; updateButtons(); layoutOverlay(); drawAll(); };
    }
    stage.appendChild(media); stage.appendChild(ovc);
    updateButtons(); refresh();
  }
  // ------------------------------------------------------------ thermique (vidéo infrarouge synchronisée)
  let irBox: HTMLElement | null = null, irVid: HTMLVideoElement | null = null, irOv: HTMLCanvasElement | null = null;
  function clearThermal() {
    if (V.ir) URL.revokeObjectURL(V.ir.url);
    V.ir = null; irBox?.remove(); irBox = irVid = irOv = null; updateIrUi();
  }
  function loadThermal(f: File) {
    if (!(media instanceof HTMLVideoElement)) { setStatus(`<span class="mid">Chargez d'abord la vidéo RGB, puis la vidéo thermique.</span>`); return; }
    clearThermal();
    V.ir = { name: f.name, url: URL.createObjectURL(f), frames: [] };
    irBox = el("div", "thermal"); irBox.title = "Vidéo thermique synchronisée (cliquer pour agrandir)";
    irVid = document.createElement("video"); irVid.src = V.ir.url; irVid.muted = true; irVid.playsInline = true; irVid.preload = "auto";
    irOv = document.createElement("canvas");
    irBox.append(irVid, irOv, el("span", "lab", "thermique"));
    if (V.irBig) irBox.classList.add("big");
    irBox.onclick = () => { V.irBig = !V.irBig; irBox?.classList.toggle("big", V.irBig); requestAnimationFrame(drawThermal); };
    stage.appendChild(irBox);
    irVid.onloadedmetadata = () => { syncIr(true); updateIrUi(); drawThermal(); };
    irVid.onseeked = () => drawThermal();
    updateIrUi(); refresh();
  }
  /** cale la vidéo thermique sur la vidéo RGB (même horloge : les deux caméras du drone filment ensemble) */
  function syncIr(force = false) {
    if (!irVid || !(media instanceof HTMLVideoElement) || (V.running && !force) || !irVid.duration) return;
    const t = clamp(media.currentTime, 0, irVid.duration - 0.05);
    if (force || Math.abs(irVid.currentTime - t) > 0.25) irVid.currentTime = t;
    if (media.paused && !irVid.paused) irVid.pause(); else if (!media.paused && irVid.paused) void irVid.play().catch(() => undefined);
  }
  function updateIrUi() {
    const f = V.ir?.frames ?? [];
    q("v-ir-name").innerHTML = V.ir ? `<b>${V.ir.name}</b>${irVid?.videoWidth ? ` · ${irVid.videoWidth}×${irVid.videoHeight}` : ""}${f.length ? ` · ${f.length} images analysées, point chaud sur ${n0((f.filter((x) => isHot(x)).length / f.length) * 100)} %` : ""}<br>Palette en fausses couleurs, sans température : « chaud » = vert à blanc, relatif à la scène. Point chaud = zone chaude compacte (${n1(HOT_MIN * 100)} à ${n0(HOT_MAX * 100)} % de l'image) ; au-delà, c'est du sol chauffé par le soleil.`
      : `Canal infrarouge filmé en même temps que la vidéo RGB (drone à double caméra) : il voit les flammes sous la fumée et la canopée.`;
    updateButtons();
  }
  /** pixels chauds = canal vert de la palette au-dessus du seuil (rouge sombre, magenta, violet = froid ; vert, jaune, blanc = chaud) */
  function thermStats(f: { g: Uint8Array; w: number; h: number }) {
    const { g, w, h } = f, thr = V.hotThr, xs: number[] = [], ys: number[] = [];
    const m = document.createElement("canvas"); m.width = w; m.height = h; const mx = m.getContext("2d")!, id = mx.createImageData(w, h);
    let nv = 0;
    for (let i = 0; i < g.length; i++) if (g[i] >= thr) {
      xs.push(i % w); ys.push((i / w) | 0); if (g[i] >= 240) nv++;
      id.data[i * 4] = 255; id.data[i * 4 + 1] = 176; id.data[i * 4 + 2] = 0; id.data[i * 4 + 3] = 255;
    }
    mx.putImageData(id, 0, 0);
    let box: [number, number, number, number] | null = null;
    if (xs.length >= 4) { xs.sort((a, b) => a - b); ys.sort((a, b) => a - b); const qt = (a: number[], p: number) => a[Math.min(a.length - 1, Math.floor(p * a.length))]; box = [qt(xs, 0.02), qt(ys, 0.02), qt(xs, 0.98) + 1, qt(ys, 0.98) + 1]; }
    return { hot: xs.length / g.length, veryHot: nv / g.length, box, mask: m };
  }
  function thermFrame(t: number): ThermFrame | null {
    if (!irVid?.videoWidth) return null;
    const w = 320, h = Math.round((irVid.videoHeight * w) / irVid.videoWidth), c = document.createElement("canvas"); c.width = w; c.height = h;
    const x = c.getContext("2d", { willReadFrequently: true })!; x.drawImage(irVid, 0, 0, w, h);
    const d = x.getImageData(0, 0, w, h).data, g = new Uint8Array(w * h);
    for (let i = 0; i < g.length; i++) g[i] = d[i * 4 + 1];
    return { t, g, w, h, ...thermStats({ g, w, h }) };
  }
  async function runThermal(ts: number[], stop: () => boolean, gen: number) {
    if (!irVid || !V.ir) return;
    const out: ThermFrame[] = [];
    for (let i = 0; i < ts.length && !stop(); i++) {
      await seek(irVid, ts[i]); const f = thermFrame(ts[i]); if (f) out.push(f);
      setStatus(`Thermique : image ${i + 1} / ${ts.length}`, ((i + 1) / ts.length) * 100);
    }
    if (gen !== V.gen || !V.ir) return;
    V.ir.frames = out; updateIrUi();
  }
  const nearestTherm = () => { const f = V.ir?.frames; if (!f?.length) return null; const t = now(); const b = f.reduce((a, x) => (Math.abs(x.t - t) < Math.abs(a.t - t) ? x : a), f[0]); return Math.abs(b.t - t) <= V.samEvery * 1.01 ? b : null; };
  function drawThermal() {
    if (!irVid || !irOv || !irBox) return;
    const r = irVid.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
    irOv.width = Math.round(r.width * dpr); irOv.height = Math.round(r.height * dpr); irOv.style.width = `${r.width}px`; irOv.style.height = `${r.height}px`;
    const c = irOv.getContext("2d")!; c.clearRect(0, 0, irOv.width, irOv.height);
    const f = nearestTherm(); if (!f) return;
    c.globalAlpha = 0.45; c.drawImage(f.mask, 0, 0, irOv.width, irOv.height); c.globalAlpha = 1;
    if (f.box && isHot(f)) { const k = irOv.width / f.w; c.strokeStyle = THERM_COLOR; c.lineWidth = 2 * dpr; c.strokeRect(f.box[0] * k, f.box[1] * k, (f.box[2] - f.box[0]) * k, (f.box[3] - f.box[1]) * k); }
  }
  q("v-ir-run").onclick = async () => {
    if (!irVid) return; const gen = ++V.gen, stop = () => V.cancel || gen !== V.gen; V.running = true; V.cancel = false; updateButtons();
    await runThermal(times(V.samEvery, V.samMax), stop, gen);
    if (gen !== V.gen) return;
    setStatus(`Thermique terminé : ${V.ir?.frames.length ?? 0} images.`); V.running = false; updateButtons(); syncIr(true); refresh();
  };

  // ------------------------------------------------------------ analyse spectrale RGB (couleur et scintillement)
  async function measureFps() {
    if (!(media instanceof HTMLVideoElement) || V.running) return;
    const v = media; q("v-fps-note").innerHTML = `<span class="spin"></span>mesure des images/s…`;
    const f = await estimateFps(v).catch(() => null);
    if (media !== v) return;
    if (f) { V.fps = f; V.fpsMeasured = true; q<HTMLInputElement>("v-fps").value = String(f); }
    else V.fpsMeasured = false;
    fpsNote();
  }
  function fpsNote() {
    q("v-fps-note").innerHTML = V.kind !== "video" ? "" : `${V.fpsMeasured ? "Mesuré" : "<span class=\"mid\">Non mesuré, à vérifier</span>"} : ${String(V.fps).replace(".", ",")} images/s. ` + (V.fps < MIN_FPS
      ? `<span class="bad">Trop peu d'images par seconde : un scintillement de 1,5 à 12 Hz n'est pas observable (il faut au moins ${MIN_FPS} images/s).</span>`
      : `Fenêtres de ${n1(WINDOW_S)} s (${windowFrames(V.fps)} images), fréquences jusqu'à ${n1(Math.min(BAND[1], V.fps / 2))} Hz.`);
    updateButtons();
  }
  q<HTMLInputElement>("v-fps").onchange = (e) => { V.fps = Math.max(1, Number((e.target as HTMLInputElement).value) || 25); V.fpsMeasured = false; fpsNote(); };
  q("v-fps-est").onclick = () => void measureFps();
  q("v-run-spec").onclick = async () => {
    if (!(media instanceof HTMLVideoElement) || V.fps < MIN_FPS) return;
    const v = media, gen = ++V.gen, stop = () => V.cancel || gen !== V.gen; V.running = true; V.cancel = false; updateButtons();
    const n = windowFrames(V.fps), L = n / V.fps, prev = v.currentTime, maxWin = 40;
    const count = Math.max(1, Math.floor(V.duration / L)), starts = count <= maxWin ? Array.from({ length: count }, (_, i) => i * L) : Array.from({ length: maxWin }, (_, i) => (i * (V.duration - L)) / (maxWin - 1));
    const w = 320, h = Math.round((v.videoHeight * w) / v.videoWidth), c = document.createElement("canvas"); c.width = w; c.height = h;
    const x = c.getContext("2d", { willReadFrequently: true })!, out: SpecWindow[] = [];
    try {
      for (let i = 0; i < starts.length && !stop(); i++) {
        const fr: Uint8ClampedArray[] = [];
        for (let k = 0; k < n && !stop(); k++) { await seek(v, starts[i] + (k + 0.5) / V.fps); x.drawImage(v, 0, 0, w, h); fr.push(x.getImageData(0, 0, w, h).data); }
        if (fr.length === n) out.push(analyseWindow(fr, w, h, V.fps, starts[i]));
        setStatus(`Spectre RGB : fenêtre ${i + 1} / ${starts.length}`, ((i + 1) / starts.length) * 100);
        await new Promise((r) => setTimeout(r, 0));
      }
    } catch (e) { if (gen === V.gen) setStatus(`<span class="bad">${String((e as Error)?.message ?? e)}</span>`); }
    if (gen !== V.gen) return;
    V.spec = out; await seek(v, prev);
    setStatus(`Spectre RGB terminé : ${out.length} fenêtres, flamme qui scintille dans ${out.filter((wv) => wv.flame >= FLAME_MIN).length}.`);
    V.running = false; updateButtons(); refresh();
  };
  const nearestSpec = () => { const sp = V.spec; if (!sp?.length) return null; const t = now(); const b = sp.reduce((a, x) => (Math.abs(x.t - t) < Math.abs(a.t - t) ? x : a), sp[0]); return t >= b.t0 - 0.05 && t <= b.t1 + 0.05 ? b : null; };
  function renderSpec() {
    const box = q("v-spec"), sp = V.spec;
    if (!sp?.length) { box.innerHTML = `<p class="note">${V.kind === "video" ? "Lancez « Analyser le spectre RGB » (panneau de gauche)." : "Analyse réservée aux vidéos (le scintillement se mesure dans le temps)."}</p>`; return; }
    const wv = nearestSpec() ?? sp.reduce((a, x) => (x.flame > a.flame ? x : a), sp[0]), pct = (v: number) => `${n1(v * 100)} %`;
    const nf = sp.filter((x) => x.flame >= FLAME_MIN).length;
    box.innerHTML = `<p class="note" style="margin-top:0">Fenêtre de ${n1(wv.t0)} à ${n1(wv.t1)} s (${wv.n} images à ${String(wv.fps).replace(".", ",")} images/s) ; flamme qui scintille dans <b>${nf} fenêtre(s) sur ${sp.length}</b>.</p>
      <canvas id="v-spec-c" style="width:100%;height:110px"></canvas>
      <table><tr><td>Couleur flamme</td><td class="num">${pct(wv.color)}</td></tr><tr><td>Scintillement 1,5-12 Hz</td><td class="num">${pct(wv.flicker)}</td></tr>
        <tr><td><b>Flamme qui scintille</b></td><td class="num"><b class="${wv.flame >= FLAME_MIN ? "bad" : ""}">${pct(wv.flame)}</b></td></tr>
        <tr><td>Fréquence dominante</td><td class="num">${wv.peakHz != null ? `${n1(wv.peakHz)} Hz` : "-"}</td></tr>
        <tr><td>Végétation verte (ExG)</td><td class="num">${pct(wv.veg)}</td></tr><tr><td>Zones grises peu saturées</td><td class="num">${pct(wv.gray)}</td></tr></table>
      <label class="toggle"><input type="checkbox" id="v-showspec" ${V.showSpec ? "checked" : ""}><span class="sw"></span><span class="lab">Afficher sur l'image<br><span class="sub">orange : flamme qui scintille ; violet : scintillement seul</span></span></label>
      <p class="note">Seuil : ${n1(FLAME_MIN * 100)} % de l'image. Faux positifs connus : phares de voitures la nuit, reflets, caméra qui bouge (drone). Zones grises : fumée possible, mais aussi ciel et béton. Évaluation : <code>python/eval_spectral.py</code>.</p>`;
    const sv = box.querySelector<HTMLInputElement>("#v-showspec"); if (sv) sv.onchange = () => { V.showSpec = sv.checked; drawAll(); };
    // spectre moyen : pixels flamme et autres pixels (échelle logarithmique)
    const cv = box.querySelector<HTMLCanvasElement>("#v-spec-c")!, dpr = window.devicePixelRatio || 1, r = cv.getBoundingClientRect();
    cv.width = Math.round(r.width * dpr); cv.height = Math.round(r.height * dpr);
    const c = cv.getContext("2d")!; c.setTransform(dpr, 0, 0, dpr, 0, 0);
    const W = r.width, H = r.height, L = 30, B = 16, fmax = wv.fps / 2, X = (f: number) => L + (f / fmax) * (W - L - 6);
    const all = [...wv.specFlame, ...wv.specOther].filter((v) => v > 0), lo = Math.log10(Math.max(1e-3, Math.min(...all, 1))), hi = Math.log10(Math.max(...all, 10));
    const Yp = (v: number) => H - B - ((Math.log10(Math.max(v, 1e-3)) - lo) / Math.max(1e-6, hi - lo)) * (H - B - 6);
    c.fillStyle = "rgba(224,92,255,0.10)"; c.fillRect(X(BAND[0]), 4, X(Math.min(BAND[1], fmax)) - X(BAND[0]), H - B - 4);
    c.font = "10px -apple-system, system-ui"; c.fillStyle = "#8796a6"; c.textAlign = "center"; c.textBaseline = "middle";
    for (let f = 0; f <= fmax; f += fmax > 10 ? 5 : 2) c.fillText(`${f} Hz`, X(f), H - 6);
    c.textAlign = "left"; c.fillText("puissance (log)", L, 8);
    const line = (sp2: number[], col: string) => { c.strokeStyle = col; c.lineWidth = 1.6; c.beginPath(); wv.freqs.forEach((f, k) => (k ? c.lineTo(X(f), Yp(sp2[k])) : c.moveTo(X(f), Yp(sp2[k])))); c.stroke(); };
    line(wv.specOther, "#8796a6"); if (wv.flame > 0) line(wv.specFlame, "#ff6a3d");
    c.fillStyle = "#ff6a3d"; c.fillText("pixels flamme", W - 150, 8); c.fillStyle = "#8796a6"; c.fillText("autres", W - 70, 8);
  }

  const layoutOverlay = () => {
    if (!media || !ovc) return; const sr = stage.getBoundingClientRect(), mr = media.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
    ovc.style.left = `${mr.left - sr.left}px`; ovc.style.top = `${mr.top - sr.top}px`; ovc.style.width = `${mr.width}px`; ovc.style.height = `${mr.height}px`;
    ovc.width = Math.round(mr.width * dpr); ovc.height = Math.round(mr.height * dpr);
  };
  new ResizeObserver(() => { layoutOverlay(); drawAll(); }).observe(stage);

  const frameSize = () => (media instanceof HTMLVideoElement ? [media.videoWidth, media.videoHeight] : media instanceof HTMLImageElement ? [media.naturalWidth, media.naturalHeight] : [0, 0]);
  const now = () => (media instanceof HTMLVideoElement ? media.currentTime : 0);

  function grab(maxSide: number): { b64: string; w: number; h: number } | null {
    if (!media) return null;
    const [fw, fh] = frameSize(); if (!fw) return null;
    const k = Math.min(1, maxSide / Math.max(fw, fh)), c = document.createElement("canvas"); c.width = Math.round(fw * k); c.height = Math.round(fh * k);
    c.getContext("2d")!.drawImage(media, 0, 0, c.width, c.height);
    return { b64: c.toDataURL("image/jpeg", 0.85).split(",")[1], w: c.width, h: c.height };
  }
  /** Positionne la vidéo ; se résout au plus tard après 4 s même si le lecteur n'émet pas « seeked ». */
  const seek = (v: HTMLVideoElement, t: number) => new Promise<void>((res) => {
    const target = clamp(t, 0, Math.max(0, v.duration - 0.05));
    if (Math.abs(v.currentTime - target) < 1e-3 && !v.seeking) { res(); return; }
    let done = false; const fin = () => { if (done) return; done = true; v.removeEventListener("seeked", fin); clearTimeout(to); res(); };
    const to = setTimeout(fin, 4000); v.addEventListener("seeked", fin); v.currentTime = target;
  });
  const times = (every: number, max: number) => { if (V.kind !== "video") return [0]; const out: number[] = []; for (let t = 0; t < V.duration && out.length < max; t += every) out.push(+t.toFixed(3)); return out; };

  // ------------------------------------------------------------ analyses
  const setStatus = (msg: string, pct?: number) => { q("v-status").innerHTML = msg; const p = q("v-prog"); p.hidden = pct === undefined; if (pct !== undefined) (p.firstElementChild as HTMLElement).style.width = `${pct}%`; };
  function updateButtons() {
    q<HTMLButtonElement>("v-run-yolo").disabled = !(media && V.status?.loaded) || V.running;
    q<HTMLButtonElement>("v-run-sam").disabled = !(media && V.health) || V.running;
    q<HTMLButtonElement>("v-ir-pick").disabled = V.kind !== "video" || V.running;
    q<HTMLButtonElement>("v-ir-run").disabled = !irVid || V.running;
    q<HTMLButtonElement>("v-run-spec").disabled = V.kind !== "video" || V.running || V.fps < MIN_FPS;
    q<HTMLButtonElement>("v-fps-est").disabled = V.kind !== "video" || V.running;
  }
  q("v-run-yolo").onclick = async () => {
    if (!media) return; const gen = ++V.gen, stop = () => V.cancel || gen !== V.gen; V.running = true; V.cancel = false; updateButtons(); V.yolo = [];
    const ts = times(V.interval, 300), prev = media instanceof HTMLVideoElement ? media.currentTime : 0;
    try {
      for (let i = 0; i < ts.length; i++) {
        if (stop()) break;
        if (media instanceof HTMLVideoElement) await seek(media, ts[i]);
        const g = grab(960); if (!g) break;
        const d = await api.detect(g.b64, V.conf, V.iou); if (gen !== V.gen) return; V.yolo.push({ t: ts[i], d });
        setStatus(`YOLO : image ${i + 1} / ${ts.length}`, ((i + 1) / ts.length) * 100); if (i % 3 === 0) refresh();
      }
      setStatus(`YOLO terminé : ${V.yolo.length} image(s), ${V.yolo.reduce((a, x) => a + x.d.detections.length, 0)} détection(s).`);
    } catch (e) { setStatus(`<span class="bad">${String((e as Error)?.message ?? e)}</span>`); }
    if (gen !== V.gen) return;
    if (media instanceof HTMLVideoElement) await seek(media, prev);
    V.running = false; updateButtons(); refresh();
  };
  q("v-run-sam").onclick = async () => {
    if (!media) return; const gen = ++V.gen, stop = () => V.cancel || gen !== V.gen; V.running = true; V.cancel = false; updateButtons();
    const prompts = V.prompts.split(",").map((s) => s.trim()).filter(Boolean);
    try {
      if (V.kind === "image") {
        setStatus(`<span class="spin"></span>SAM 3.1 : image…`);
        const g = grab(1536)!; const r = prompts.length ? await api.remote<SegImageResp>("POST", V.settings, "/v1/segment/image", { image_b64: g.b64, prompts, mask_scale: 0.5 }) : null;
        if (gen !== V.gen) return; V.sam = r ? { res: null, img: r } : null;
        if (V.withVeg) { setStatus(`<span class="spin"></span>Forêt et végétation…`); const vr = await api.remote<VegResp>("POST", V.settings, "/v1/vegetation", { frames_b64: [g.b64], times_s: [0] }); if (gen !== V.gen) return; V.veg = vr; }
        setStatus(`Terminé${r ? ` : SAM ${n0(r.elapsed_ms)} ms` : ""}${V.veg ? ` ; végétation ${n0(V.veg.elapsed_ms)} ms` : ""}.`);
      } else {
        const ts = times(V.samEvery, V.samMax), frames: string[] = [], prev = (media as HTMLVideoElement).currentTime;
        for (let i = 0; i < ts.length && !stop(); i++) { await seek(media as HTMLVideoElement, ts[i]); frames.push(grab(1280)!.b64); setStatus(`Extraction des images : ${i + 1} / ${ts.length}`, ((i + 1) / ts.length) * 25); }
        await seek(media as HTMLVideoElement, prev);
        if (!stop() && irVid) await runThermal(ts, stop, gen);   // local, mêmes instants que SAM
        if (!stop() && V.withVeg) {
          let acc: VegResp | null = null;
          for (let k = 0; k < frames.length && !stop(); k += 16) {   // par lots : requêtes de taille raisonnable
            const r = await api.remote<VegResp>("POST", V.settings, "/v1/vegetation", { frames_b64: frames.slice(k, k + 16), times_s: ts.slice(k, k + 16) });
            r.frames.forEach((fr) => (fr.index += k));
            const prevAcc: VegResp | null = acc as VegResp | null;
            acc = prevAcc ? { width: prevAcc.width, height: prevAcc.height, model: prevAcc.model, frames: prevAcc.frames.concat(r.frames), elapsed_ms: prevAcc.elapsed_ms + r.elapsed_ms } : r;
            if (gen !== V.gen) return; V.veg = acc;
            setStatus(`Forêt et végétation : ${Math.min(frames.length, k + 16)} / ${frames.length}`, 25 + 10 * Math.min(1, (k + 16) / frames.length));
          }
          refresh();
        }
        if (!stop() && prompts.length) {
          const { job_id } = await api.remote<{ job_id: string }>("POST", V.settings, "/v1/segment/video", { frames_b64: frames, times_s: ts, prompts, mask_scale: 0.35 });
          for (;;) {
            await new Promise((r) => setTimeout(r, 1000));
            const j = await api.remote<VideoJob>("GET", V.settings, `/v1/jobs/${job_id}`);
            setStatus(`SAM 3.1 sur le serveur : ${n0(j.progress * 100)} %`, 25 + j.progress * 75);
            if (j.status === "error") throw new Error(j.error ?? "erreur du serveur");
            if (gen !== V.gen) return;
            if (j.status === "done" && j.result) { V.sam = { res: j.result, img: null }; break; }
            if (stop()) break;
          }
          setStatus(V.sam ? `Terminé : ${V.sam.res!.frames.length} images (SAM ${V.sam.res!.model}${V.veg ? ", végétation ADE20K" : ""}).` : "Annulé.");
        }
      }
    } catch (e) { if (gen === V.gen) setStatus(`<span class="bad">${String((e as Error)?.message ?? e)}</span>`); }
    if (gen !== V.gen) return;
    V.running = false; updateButtons(); syncIr(true); refresh();
  };

  // ------------------------------------------------------------ observations, alertes, géolocalisation
  function observations(): Obs[] {
    const out: Obs[] = [];
    for (const { t, d } of V.yolo) d.detections.forEach((x, k) => { if (x.score >= V.conf) out.push({ id: `y${t}-${k}`, t, source: "yolo", cls: x.name, conf: x.score, box: [x.x1, x.y1, x.x2, x.y2], frameW: d.width, frameH: d.height }); });
    const s = V.sam;
    if (s?.res) for (const f of s.res.frames) for (const o of f.objects) out.push({ id: `s${f.index}-${o.prompt}-${o.obj_id}`, t: f.t, source: "sam3.1", cls: o.prompt, conf: o.score, box: o.box as [number, number, number, number], frameW: s.res.width, frameH: s.res.height, areaFrac: o.area_frac });
    if (s?.img) for (const r of s.img.results) r.objects.forEach((o, k) => out.push({ id: `si-${r.prompt}-${k}`, t: 0, source: "sam3.1", cls: r.prompt, conf: o.score, box: o.box as [number, number, number, number], frameW: s.img!.width, frameH: s.img!.height, areaFrac: o.area_frac }));
    if (V.ir) for (const f of V.ir.frames) if (f.box && isHot(f)) out.push({ id: `th${f.t}`, t: f.t, source: "thermique", cls: "hotspot", conf: Math.min(1, f.hot / 0.02), box: f.box, frameW: f.w, frameH: f.h, areaFrac: f.hot });
    if (V.spec) for (const wv of V.spec) if (wv.box && wv.flame >= FLAME_MIN) out.push({ id: `sp${wv.t0.toFixed(2)}`, t: wv.t, source: "spectre RGB", cls: "fire", conf: Math.min(1, wv.flame / 0.02), box: wv.box, frameW: wv.w, frameH: wv.h, areaFrac: wv.flame });
    if (V.veg) for (const f of V.veg.frames) if (f.fractions.vegetation >= 0.01) out.push({ id: `v${f.index}`, t: f.t, source: "segmentation", cls: "forest", conf: f.confidence, box: [0, 0, V.veg.width, V.veg.height], frameW: V.veg.width, frameH: V.veg.height, areaFrac: f.fractions.vegetation });
    return out.sort((a, b) => a.t - b.t || b.conf - a.conf);
  }
  const nearestVeg = () => { if (!V.veg?.frames.length) return null; const t = now(); return V.veg.frames.reduce((b, x) => (Math.abs(x.t - t) < Math.abs(b.t - t) ? x : b), V.veg.frames[0]); };

  /** Part de forêt (BD Forêt) dans le champ de la caméra, entre dmin et dmax km : contexte géographique de la vue. */
  function forestInView(): { share: number; n: number; byType: [string, number][] } | null {
    if (!V.cam.known) return null;
    const d = init.domain, fuel = fuelBytes ??= Uint8Array.from(atob(init.fuel.b64), (ch) => ch.charCodeAt(0));
    const counts = new Map<number, number>(); let n = 0;
    for (let a = -V.cam.fov / 2; a <= V.cam.fov / 2; a += 1) for (let km = Math.max(0.1, V.dmin); km <= V.dmax; km += 0.1) {
      const b = ((V.cam.az + a) * Math.PI) / 180;
      const lon = V.cam.lon + (km * 1000 * Math.sin(b)) / (111320 * Math.cos((V.cam.lat * Math.PI) / 180)), lat = V.cam.lat + (km * 1000 * Math.cos(b)) / 111320;
      const ix = Math.floor(((lon - d.lon_min) / (d.lon_max - d.lon_min)) * d.nx), iy = Math.floor(((d.lat_max - lat) / (d.lat_max - d.lat_min)) * d.ny);
      if (ix < 0 || iy < 0 || ix >= d.nx || iy >= d.ny) continue;
      const v = fuel[iy * d.nx + ix]; counts.set(v, (counts.get(v) ?? 0) + km); n += km;   // poids ∝ distance : échantillonnage uniforme en surface
    }
    if (!n) return { share: 0, n: 0, byType: [] };
    const share = [...counts].filter(([k]) => FOREST_FUELS.has(k)).reduce((s2, [, v]) => s2 + v, 0) / n;
    return { share, n, byType: [...counts].sort((x, y) => y[1] - x[1]).slice(0, 4).map(([k, v]) => [init.fuel_names[k] ?? String(k), v / n]) };
  }
  let fuelBytes: Uint8Array | undefined;
  const LIDAR_NAMES: Record<string, string> = { canopy_h95_m: "Hauteur canopée p95 (m)", cover_gt2m: "Couvert > 2 m", understory_0p5_2m: "Sous-bois 0,5-2 m", trees_per_ha: "Arbres / ha" };
  function renderVeg() {
    const f = nearestVeg(), fv = forestInView(), pct = (x: number) => `${n0(x * 100)} %`;
    const img = f ? `<table><tr><td>Végétation totale</td><td class="num"><b>${pct(f.fractions.vegetation)}</b></td></tr>
        <tr><td>Arbres</td><td class="num">${pct(f.fractions.tree)}</td></tr><tr><td>Herbe, plantes</td><td class="num">${pct(f.fractions.grass + f.fractions.plant)}</td></tr><tr><td>Cultures, champs</td><td class="num">${pct(f.fractions.field)}</td></tr>
        <tr><td>Confiance moyenne</td><td class="num">${f.confidence.toFixed(2)}</td></tr></table>
        <p class="note">Image à ${clock(f.t).slice(6)} ; classes dominantes : ${f.top_classes.slice(0, 3).map((c) => `${c.name} ${n0(c.frac * 100)} %`).join(", ")}. ${V.veg!.model}. Un versant boisé lointain est souvent classé « mountain ».</p>
        <label class="toggle"><input type="checkbox" id="v-showveg" ${V.showVeg ? "checked" : ""}><span class="sw"></span><span class="lab">Afficher le masque de végétation</span></label>`
      : `<p class="note">Lancez « Détecter feu, fumée et forêt » (case forêt cochée) : chaque image reçoit la part d'arbres, d'herbe et de cultures.</p>`;
    const geo = fv ? (fv.n ? `<p class="note">Dans le champ de la caméra (azimut ${n0(V.cam.az)}° ± ${n0(V.cam.fov / 2)}°, ${V.dmin} à ${V.dmax} km), d'après la BD Forêt : <b>${pct(fv.share)} de forêt</b> (${fv.byType.map(([k, v]) => `${k} ${n0(v * 100)} %`).join(", ")}).</p>` : `<p class="note">Le champ de la caméra sort de la zone cartographiée.</p>`)
      : `<p class="note">Caméra non géolocalisée : la part de forêt dans le champ (BD Forêt) n'est pas calculable.</p>`;
    const t0 = V.lidar?.[0], c = t0?.burnt_vs_unburnt;
    const lidar = t0 ? `<p class="note"><b>Avant le feu, LiDAR HD et Sylva</b> : dalle ${t0.tile} (acquise le ${t0.acquisition.split("-").reverse().join("/")}), ${n0((t0.burnt_fraction ?? 0) * 100)} % brûlée le 12/07/2026.</p>
        ${c ? `<table><tr><th>Médiane</th><th class="num">Brûlé</th><th class="num">Épargné</th><th class="num">AUC</th></tr>${Object.entries(c).filter(([k]) => k !== "trees_per_ha").map(([k, v]) => `<tr><td>${LIDAR_NAMES[k] ?? k}</td><td class="num">${v.burnt_median.toFixed(k.includes("_m") ? 1 : 2)}</td><td class="num">${v.unburnt_median.toFixed(k.includes("_m") ? 1 : 2)}</td><td class="num">${v.effect_auc.toFixed(2)}</td></tr>`).join("")}</table>` : ""}
        ${t0.figure_png_b64 ? `<img id="v-lidar-fig" src="data:image/png;base64,${t0.figure_png_b64}" style="width:100%;margin-top:6px;border-radius:6px;cursor:zoom-in" title="Agrandir">` : ""}
        <p class="note">Association sur une dalle (cellules voisines non indépendantes), pas une cause. Autre dalle : <code>python python/vegetation_lidar.py --tile X_Y</code>.</p>`
      : `<p class="note">Structure LiDAR : ${V.lidarErr || "chargement"}.</p>`;
    q("v-veg").innerHTML = `<p class="note" style="margin-top:0"><b>Dans l'image</b></p>${img}<p class="note"><b>Dans le champ de la caméra</b></p>${geo}${lidar}`;
    const sv = root.querySelector<HTMLInputElement>("#v-showveg"); if (sv) sv.onchange = () => { V.showVeg = sv.checked; drawAll(); };
    const fig = root.querySelector<HTMLImageElement>("#v-lidar-fig");
    if (fig) fig.onclick = () => { const m = document.getElementById("modal")!; m.hidden = false; m.innerHTML = `<div class="box"><button class="btn small x" id="mx">Fermer</button><h2>Végétation avant le feu (LiDAR HD IGN, Sylva)</h2><img src="${fig.src}" style="width:100%"></div>`; m.onclick = (e) => { if (e.target === m || (e.target as HTMLElement).id === "mx") m.hidden = true; }; };
  }
  const obsTmin = (o: Obs) => localToT(V.startLocal) + o.t / 60;
  function geoOf(o: Obs): Geo {
    if (!isEvent(o.cls)) return { level: "none", usable: false, reason: "pas un événement (contexte)" };
    if (!V.cam.known) return { level: "none", usable: false, reason: "caméra inconnue : non géolocalisable" };
    const xc = (o.box[0] + o.box[2]) / 2 / o.frameW, az = (V.cam.az + (xc - 0.5) * V.cam.fov + 360) % 360;
    const tm = obsTmin(o), inWin = tm >= 0 && tm < init.hours * 60;
    if (o.conf < V.geoConf) return { level: "direction", usable: false, az, reason: `direction ${n0(az)}° mais confiance < ${V.geoConf.toFixed(2)} : non retenue comme front` };
    if (!inWin) return { level: "direction", usable: false, az, reason: "hors de la fenêtre d'étude (8-16 juillet 2026) : pas de météo ni de propagation" };
    return { level: "direction", usable: true, az, reason: `direction ${n0(az)}° ; distance inconnue (${V.dmin}-${V.dmax} km tirés au hasard)` };
  }
  function alerts(obs: Obs[]): { t: number; cls: string; hits: number; therm: boolean | null }[] {
    const src = V.yolo.length ? "yolo" : V.sam ? "sam3.1" : V.ir?.frames.length ? "thermique" : V.spec?.length ? "spectre RGB" : "sam3.1", ts = [...new Set(obs.filter((o) => o.source === src).map((o) => o.t))];
    const grid = (src === "yolo" ? V.yolo.map((x) => x.t) : src === "thermique" ? V.ir!.frames.map((f) => f.t) : src === "spectre RGB" ? V.spec!.map((wv) => wv.t) : V.sam?.res?.frames.map((f) => f.t) ?? ts);
    const hit = grid.map((t) => obs.filter((o) => o.source === src && o.t === t && isEvent(o.cls) && o.conf >= V.alertConf));
    const out: { t: number; cls: string; hits: number; therm: boolean | null }[] = [];
    const therm = (t: number) => (src === "thermique" || !V.ir?.frames.length ? null : V.ir.frames.some((f) => Math.abs(f.t - t) <= V.alertN * V.samEvery && isHot(f)));
    // une alerte par épisode : elle se déclenche quand K des N dernières images détectent, et se réarme après N images sans détection
    let armed = true;
    for (let i = 0; i < grid.length; i++) {
      const win = hit.slice(Math.max(0, i - V.alertN + 1), i + 1).filter((h) => h.length);
      if (armed && win.length >= V.alertK) { out.push({ t: grid[i], cls: hit[i][0]?.cls ?? win[win.length - 1][0].cls, hits: win.length, therm: therm(grid[i]) }); armed = false; }
      else if (!armed && win.length === 0) armed = true;
    }
    return out;
  }
  const clock = (t: number) => { const d = new Date(Date.parse(V.startLocal + ":00Z") + t * 1000); return d.toISOString().slice(5, 10).split("-").reverse().join("/") + " " + d.toISOString().slice(11, 19); };

  /** Part des images analysées où le RGB (YOLO ou SAM) voit feu ou fumée, où le thermique voit un point chaud, et les deux. */
  function fusionSummary(obs: Obs[]): string {
    const tf = V.ir?.frames; if (!tf?.length) return "";
    const rgb = obs.filter((o) => (o.source === "yolo" || o.source === "sam3.1") && ["fire", "smoke"].includes(o.cls.toLowerCase()) && o.conf >= V.alertConf);
    const grid = V.sam?.res?.frames.map((f) => f.t) ?? (V.yolo.length ? V.yolo.map((y) => y.t) : []);
    const pct = (k: number, n: number) => `${n0((k / Math.max(1, n)) * 100)} %`;
    const thAt = (t: number) => { const f = tf.reduce((b, x) => (Math.abs(x.t - t) < Math.abs(b.t - t) ? x : b), tf[0]); return Math.abs(f.t - t) <= V.samEvery && isHot(f); };
    if (!grid.length) return `<p class="note">Thermique : point chaud sur ${pct(tf.filter(isHot).length, tf.length)} des ${tf.length} images.</p>`;
    const rgbAt = (t: number) => rgb.some((o) => Math.abs(o.t - t) < 1e-3), fireAt = (t: number) => rgb.some((o) => Math.abs(o.t - t) < 1e-3 && o.cls.toLowerCase() === "fire");
    const nR = grid.filter(rgbAt).length, nF = grid.filter(fireAt).length, nT = grid.filter(thAt).length, nB = grid.filter((t) => rgbAt(t) && thAt(t)).length, nE = grid.filter((t) => rgbAt(t) || thAt(t)).length;
    return `<table style="margin-top:6px"><tr><th>Sur ${grid.length} images</th><th class="num">part</th></tr>
      <tr><td>RGB : feu ou fumée</td><td class="num">${pct(nR, grid.length)}</td></tr><tr><td>RGB : flammes</td><td class="num">${pct(nF, grid.length)}</td></tr>
      <tr><td>Thermique : point chaud</td><td class="num">${pct(nT, grid.length)}</td></tr><tr><td>Les deux</td><td class="num">${pct(nB, grid.length)}</td></tr><tr><td>L'un ou l'autre</td><td class="num"><b>${pct(nE, grid.length)}</b></td></tr></table>
      <p class="note">Confiance RGB ≥ ${V.alertConf.toFixed(2)} ; point chaud : zone chaude compacte, ${n1(HOT_MIN * 100)} à ${n0(HOT_MAX * 100)} % de l'image.</p>`;
  }
  function renderRight() {
    const obs = observations(), al = alerts(obs);
    q("v-alerts").innerHTML = (al.length ? `<table>${al.map((a) => `<tr><td><span class="badge ember">ALERTE</span> ${clock(a.t)}</td><td class="num">${a.cls} · ${a.hits}/${V.alertN}${a.therm == null ? "" : a.therm ? ` · <span class="good">confirmée thermique</span>` : ` · <span class="mid">sans point chaud</span>`}</td></tr>`).join("")}</table>` : `<p class="note">${obs.length ? "Aucune alerte avec ces réglages." : "Lancez une analyse pour voir les alertes."}</p>`) + fusionSummary(obs);
    const shown = obs.filter((o) => V.obsFilter === "all" || (V.obsFilter === "events" ? isEvent(o.cls) : o.cls === "forest"));
    const rows = [...shown].sort((a, b) => b.conf - a.conf).slice(0, 40).sort((a, b) => a.t - b.t);
    q("v-obs").innerHTML = rows.length ? `<table><tr><th>Heure</th><th>Classe</th><th class="num">Conf.</th><th>Géoloc.</th></tr>${rows.map((o) => {
      const g = geoOf(o), cls = g.usable ? "ok" : g.level === "direction" ? "low" : "none";
      return `<tr data-o="${o.id}" class="${o.id === V.selected ? "sel" : ""}" style="cursor:pointer"><td>${clock(o.t).slice(6)}<br><span style="color:var(--dim);font-size:10px">${o.source}</span></td><td><span style="color:${colorOf(o.cls)}">●</span> ${o.cls}${o.areaFrac != null ? ` <span style="color:var(--dim)">${n1(o.areaFrac * 100)} %</span>` : ""}</td><td class="num">${o.conf.toFixed(2)}</td><td><span class="geo ${cls}" title="${g.reason}">${g.usable ? "direction" : g.level === "direction" ? "faible" : "aucune"}</span></td></tr>`;
    }).join("")}</table><p class="note">${shown.length} observation(s) (40 plus sûres affichées) ; forêt : part de végétation de l'image.</p>` : `<p class="note">Aucune observation.</p>`;
    q("v-obs").querySelectorAll<HTMLElement>("tr[data-o]").forEach((r) => (r.onclick = () => { V.selected = r.dataset.o!; const o = obs.find((x) => x.id === V.selected); if (o && media instanceof HTMLVideoElement) media.currentTime = o.t; refresh(); }));
    renderVeg(); renderSpec();
    const sel = obs.find((o) => o.id === V.selected), g = sel ? geoOf(sel) : null;
    q("v-geo").innerHTML = sel && g ? `<p class="note"><b>${sel.cls}</b> (${sel.conf.toFixed(2)}, ${sel.source}) : <span class="${g.usable ? "good" : "mid"}">${g.reason}</span></p>` : `<p class="note">Cliquez une observation dans la liste.</p>`;
    q<HTMLButtonElement>("v-forecast").disabled = !(g && g.usable);
    q<HTMLButtonElement>("v-forecast").onclick = () => {
      if (!sel || !g?.usable) return;
      bus.toMap({ seed: { lon: V.cam.lon, lat: V.cam.lat, az_deg: g.az!, d_min_km: V.dmin, d_max_km: Math.max(V.dmax, V.dmin + 0.5), t_min: obsTmin(sel) }, cam: { lon: V.cam.lon, lat: V.cam.lat, az: V.cam.az, fov: V.cam.fov }, rays: [{ az: g.az!, cls: sel.cls }], label: `détection « ${sel.cls} » (${sel.conf.toFixed(2)}) de ${V.name}` });
    };
  }
  const exportObs = async (fmt: "json" | "csv") => {
    const obs = observations(), rows = obs.map((o) => { const g = geoOf(o); return { id: o.id, observation_time_local: clock(o.t), t_s: o.t, source: o.source, class: o.cls, confidence: +o.conf.toFixed(4), bbox_px: o.box.map((v) => Math.round(v)), frame: [o.frameW, o.frameH], mask_area_frac: o.areaFrac ?? null, camera: V.cam.known ? { lat: V.cam.lat, lon: V.cam.lon, azimuth_deg: V.cam.az, fov_deg: V.cam.fov } : null, georeferencing: { level: g.level, azimuth_deg: g.az != null ? +g.az.toFixed(1) : null, usable_for_spread: g.usable, reason: g.reason } }; });
    const stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-");
    const content = fmt === "json" ? JSON.stringify({ video: V.name, start_local: V.startLocal, note: "observations (détections visibles), distinctes des sorties du modèle de propagation", observations: rows }, null, 1)
      : ["id,observation_time_local,source,class,confidence,x1,y1,x2,y2,azimuth_deg,usable_for_spread,reason", ...rows.map((r) => [r.id, r.observation_time_local, r.source, r.class, r.confidence, ...r.bbox_px, r.georeferencing.azimuth_deg ?? "", r.georeferencing.usable_for_spread, `"${r.georeferencing.reason}"`].join(","))].join("\n");
    try { q("v-exp-msg").textContent = `Enregistré : ${await api.exportFile(`fw-observations-${stamp}.${fmt}`, content, fmt === "json" ? "application/json" : "text/csv")}`; } catch (e) { q("v-exp-msg").textContent = String(e); }
  };
  q("v-exp-json").onclick = () => void exportObs("json"); q("v-exp-csv").onclick = () => void exportObs("csv");

  // ------------------------------------------------------------ dessin : calque et frise
  function maskCanvas(key: string, o: SegObject): HTMLCanvasElement | null {
    const c = maskCache.get(key); if (c && c !== "loading") return c; if (c === "loading") return null;
    maskCache.set(key, "loading"); const i = new Image();
    i.onload = () => {
      const cv = document.createElement("canvas"); cv.width = i.naturalWidth; cv.height = i.naturalHeight; const x = cv.getContext("2d")!; x.drawImage(i, 0, 0);
      const d = x.getImageData(0, 0, cv.width, cv.height), col = colorOf(o.prompt), rgb = [1, 3, 5].map((k) => parseInt(col.slice(k, k + 2), 16));
      for (let k = 0; k < d.data.length; k += 4) { const on = d.data[k] > 127; d.data[k] = rgb[0]; d.data[k + 1] = rgb[1]; d.data[k + 2] = rgb[2]; d.data[k + 3] = on ? 255 : 0; }
      x.putImageData(d, 0, 0); maskCache.set(key, cv); drawAll();
    };
    i.src = `data:image/png;base64,${o.mask_png_b64}`; return null;
  }
  function drawOverlay() {
    if (!ovc) return; const c = ovc.getContext("2d")!, W = ovc.width, H = ovc.height; c.clearRect(0, 0, W, H);
    const t = now(), dpr = window.devicePixelRatio || 1;
    // masques SAM (image la plus proche dans le temps)
    let objs: { o: SegObject; key: string }[] = [];
    if (V.sam?.res) { const f = V.sam.res.frames.reduce((b, x) => (Math.abs(x.t - t) < Math.abs(b.t - t) ? x : b), V.sam.res.frames[0]); if (f && Math.abs(f.t - t) <= V.samEvery * 1.01) objs = f.objects.map((o) => ({ o, key: `${f.index}:${o.obj_id}:${o.prompt}` })); }
    if (V.sam?.img) objs = V.sam.img.results.flatMap((r) => r.objects.map((o, k) => ({ o, key: `img:${r.prompt}:${k}` })));
    for (const { o, key } of objs) { const m = maskCanvas(key, o); if (m) { c.globalAlpha = o.prompt === "forest" ? 0.22 : 0.42; c.drawImage(m, 0, 0, W, H); c.globalAlpha = 1; } }
    // masque de végétation (vert), image la plus proche
    const vf = nearestVeg();
    if (vf && V.showVeg && (V.kind === "image" || Math.abs(vf.t - t) <= V.samEvery * 1.01)) {
      const m = maskCanvas(`veg:${vf.index}`, { prompt: "forest", obj_id: 0, score: vf.confidence, box: [], area_frac: vf.fractions.vegetation, mask_png_b64: vf.mask_png_b64 });
      if (m) { c.globalAlpha = 0.3; c.drawImage(m, 0, 0, W, H); c.globalAlpha = 1; }
    }
    // analyse spectrale RGB : flamme qui scintille (orange), scintillement seul (violet)
    const sw = V.showSpec ? nearestSpec() : null;
    if (sw) { c.imageSmoothingEnabled = false; c.globalAlpha = 0.6; c.drawImage(sw.mask, 0, 0, W, H); c.globalAlpha = 1; c.imageSmoothingEnabled = true; }
    // boîtes YOLO
    if (V.yolo.length) {
      const e = V.yolo.reduce((b, x) => (Math.abs(x.t - t) < Math.abs(b.t - t) ? x : b), V.yolo[0]);
      if (Math.abs(e.t - t) <= Math.max(V.interval, 0.3) * 0.75 + 0.05) {
        const k = W / e.d.width; c.font = `${12 * dpr}px -apple-system, system-ui`; c.lineWidth = 2.5 * dpr;
        for (const d of e.d.detections.filter((x) => x.score >= V.conf)) {
          const col = colorOf(d.name); c.strokeStyle = col; c.strokeRect(d.x1 * k, d.y1 * k, (d.x2 - d.x1) * k, (d.y2 - d.y1) * k);
          const lab = `${d.name} ${d.score.toFixed(2)}`, tw = c.measureText(lab).width + 10 * dpr; c.fillStyle = col; c.fillRect(d.x1 * k, Math.max(0, d.y1 * k - 18 * dpr), tw, 18 * dpr); c.fillStyle = "#000"; c.fillText(lab, d.x1 * k + 5 * dpr, Math.max(13 * dpr, d.y1 * k - 5 * dpr));
        }
      }
    }
    stage.querySelectorAll(".badge-alert").forEach((n) => n.remove());
    const al = alerts(observations()); if (al.some((a) => t >= a.t && t <= a.t + V.alertN * V.interval + 1)) stage.appendChild(el("div", "badge-alert", "ALERTE FEU / FUMÉE"));
  }
  function drawTimeline() {
    const dpr = window.devicePixelRatio || 1, r = tlc.getBoundingClientRect(); tlc.width = Math.round(r.width * dpr); tlc.height = Math.round(r.height * dpr);
    const c = tlc.getContext("2d")!; c.setTransform(dpr, 0, 0, dpr, 0, 0); const W = r.width, H = r.height, L = 40, R = 10; c.clearRect(0, 0, W, H);
    c.font = "10.5px -apple-system, system-ui"; c.textBaseline = "middle";
    const dur = Math.max(V.duration, 1), x = (t: number) => L + (t / dur) * (W - L - R);
    c.strokeStyle = "rgba(255,255,255,0.08)"; for (let k = 0; k <= 4; k++) { const y = 14 + (k / 4) * (H - 44); c.beginPath(); c.moveTo(L, y); c.lineTo(W - R, y); c.stroke(); }
    c.fillStyle = "#8796a6"; c.textAlign = "right"; c.fillText("1,0", L - 6, 14); c.fillText("0", L - 6, H - 30);
    const y = (v: number) => H - 30 - v * (H - 44);
    for (const cls of ["smoke", "fire"]) {
      c.strokeStyle = colorOf(cls); c.fillStyle = colorOf(cls); c.lineWidth = 2; c.beginPath(); let st = false;
      for (const { t, d } of V.yolo) { const m = Math.max(0, ...d.detections.filter((z) => z.name.toLowerCase() === cls).map((z) => z.score)); st ? c.lineTo(x(t), y(m)) : c.moveTo(x(t), y(m)); st = true; }
      c.stroke(); for (const { t, d } of V.yolo) { const m = Math.max(0, ...d.detections.filter((z) => z.name.toLowerCase() === cls).map((z) => z.score)); if (m > 0) { c.beginPath(); c.arc(x(t), y(m), 2.6, 0, 6.3); c.fill(); } }
    }
    if (V.sam?.res) for (const f of V.sam.res.frames) { let off = 0; for (const o of f.objects) { c.fillStyle = colorOf(o.prompt); c.globalAlpha = 0.55; const h = Math.min(1, o.area_frac * 2.5) * (H - 44) * 0.5; c.fillRect(x(f.t) - 3 + off, H - 30 - h, 4, h); off += 0; } c.globalAlpha = 1; }
    if (V.veg && V.veg.frames.length > 1) {
      c.strokeStyle = colorOf("forest"); c.lineWidth = 1.6; c.setLineDash([4, 3]); c.beginPath();
      V.veg.frames.forEach((f, i) => (i ? c.lineTo(x(f.t), y(f.fractions.vegetation)) : c.moveTo(x(f.t), y(f.fractions.vegetation)))); c.stroke(); c.setLineDash([]);
    }
    if (V.spec && V.spec.length > 1) {
      c.strokeStyle = SPEC_COLOR; c.lineWidth = 1.6; c.beginPath();
      V.spec.forEach((wv, i) => { const v = Math.min(1, wv.flame / 0.02); i ? c.lineTo(x(wv.t), y(v)) : c.moveTo(x(wv.t), y(v)); }); c.stroke();
    }
    if (V.ir && V.ir.frames.length > 1) {
      c.strokeStyle = THERM_COLOR; c.lineWidth = 1.6; c.setLineDash([2, 2]); c.beginPath();
      V.ir.frames.forEach((f, i) => { const v = Math.min(1, f.hot / 0.02); i ? c.lineTo(x(f.t), y(v)) : c.moveTo(x(f.t), y(v)); }); c.stroke(); c.setLineDash([]);
    }
    for (const a of alerts(observations())) { c.fillStyle = "#ff3b30"; c.beginPath(); c.moveTo(x(a.t) - 5, 15); c.lineTo(x(a.t) + 5, 15); c.lineTo(x(a.t), 23); c.closePath(); c.fill(); }
    c.textAlign = "center"; c.fillStyle = "#8796a6"; for (let k = 0; k <= 5; k++) c.fillText(`${n0((dur * k) / 5)} s`, x((dur * k) / 5), H - 12);
    c.fillStyle = "#fff"; c.fillRect(x(now()) - 1, 8, 2, H - 38);
    c.textAlign = "left"; c.fillStyle = "#9fb4c7"; c.fillText("● fumée (YOLO)", L + 10, 9); c.fillStyle = "#ff6a3d"; c.fillText("● feu (YOLO)", L + 110, 9); c.fillStyle = "#4ade80"; c.fillText("┄ végétation", L + 200, 9); c.fillStyle = THERM_COLOR; c.fillText("┄ thermique", L + 285, 9); c.fillStyle = SPEC_COLOR; c.fillText("— spectre RGB", L + 360, 9); c.fillStyle = "#8796a6"; c.fillText("barres : masques SAM · ▼ alerte", L + 450, 9);
  }
  tlc.onclick = (e) => { if (!(media instanceof HTMLVideoElement)) return; const r = tlc.getBoundingClientRect(); media.currentTime = clamp(((e.clientX - r.left - 40) / (r.width - 50)) * V.duration, 0, V.duration); };
  const drawAll = () => { drawOverlay(); drawThermal(); drawTimeline(); };
  function refresh() { renderRight(); drawAll(); }
  refresh();
  window.addEventListener("keydown", (e) => { if ((e.target as HTMLElement).tagName === "INPUT") return; if (e.code === "Escape") V.cancel = true; });
  q("v-prog").addEventListener("dblclick", () => (V.cancel = true));
}

function toB64(buf: ArrayBuffer): string {
  let s = ""; const b = new Uint8Array(buf);
  for (let i = 0; i < b.length; i += 0x8000) s += String.fromCharCode(...b.subarray(i, i + 0x8000));
  return btoa(s);
}
