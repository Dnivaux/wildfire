import * as api from "./api";
import { bus } from "./bus";
import type { Detections, DetectorStatus, Init, SegImageResp, SegObject, SegVideoResult, ServerHealth, Settings, VideoJob } from "./types";
import { bearing, clamp, distKm, el, localToT, n0, n1, tToLocal } from "./util";

interface Env { init: Init; getT: () => number }
/** Observation = ce qui est visible à un instant donné (distincte des sorties de modèle de propagation). */
interface Obs { id: string; t: number; source: "yolo" | "sam3.1"; cls: string; conf: number; box: [number, number, number, number]; frameW: number; frameH: number; areaFrac?: number }
interface Geo { level: "none" | "direction"; usable: boolean; az?: number; reason: string }

const COLORS: Record<string, string> = { fire: "#ff6a3d", smoke: "#9fb4c7", forest: "#4ade80" };
const colorOf = (c: string) => COLORS[c.toLowerCase()] ?? "#5aa9ff";
const isEvent = (c: string) => ["fire", "smoke"].includes(c.toLowerCase());

const V = {
  kind: "" as "" | "video" | "image", name: "", url: "", duration: 0,
  startLocal: "", interval: 1, conf: 0.25, iou: 0.5, alertK: 3, alertN: 5, alertConf: 0.35,
  prompts: "fire, smoke, forest", samEvery: 2, samMax: 60,
  yolo: [] as { t: number; d: Detections }[], sam: null as null | { res: SegVideoResult | null; img: SegImageResp | null },
  cam: { known: false, lon: 2.5585, lat: 48.3835, az: 70, fov: 60, id: "" },
  dmin: 1, dmax: 15, geoConf: 0.4, selected: "",
  settings: { server_url: "http://127.0.0.1:8765", token: "", python: "" } as Settings,
  health: null as ServerHealth | null, status: null as DetectorStatus | null,
  running: false, cancel: false,
};

export function initVideoView(root: HTMLElement, env: Env) {
  const { init } = env;
  V.startLocal = tToLocal(env.getT());
  const cams = init.cameras.map((c) => ({ c, d: distKm(init.grid_point[0], init.grid_point[1], c.lon, c.lat) })).sort((a, b) => a.d - b.d).slice(0, 40);

  root.innerHTML = `
  <aside class="vpanel glass"><div class="pane" id="v-left">
    <h3>Source</h3>
    <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap"><button class="btn small" id="v-pick">Choisir une vidéo ou une image…</button><input type="file" id="v-file" accept="video/*,image/*" hidden><span class="note" id="v-name" style="margin:0">aucun fichier</span></div>
    <div class="row wide"><label>Début (heure locale)</label><input type="datetime-local" id="v-start" value="${V.startLocal}"></div>
    <p class="note">L'heure de début donne l'<b>heure d'observation</b> de chaque détection (enregistrée avec la confiance).</p>
    <h3>Caméra (géolocalisation)</h3>
    <label class="toggle"><input type="checkbox" id="v-cam-known"><span class="sw"></span><span class="lab">Position et visée de la caméra connues</span></label>
    <div id="v-cam-box" style="opacity:.45;pointer-events:none">
      <div class="row wide"><label>Caméra OSM</label><select id="v-cam-sel"><option value="">position saisie</option>${cams.map((x) => `<option value="${x.c.id}">#${x.c.id} · ${n1(x.d)} km du foyer${x.c.direction != null ? ` · ${n0(x.c.direction)}°` : ""}</option>`).join("")}</select></div>
      <div class="row wide"><label>Latitude</label><input type="number" id="v-lat" step="0.0001" value="${V.cam.lat}"></div>
      <div class="row wide"><label>Longitude</label><input type="number" id="v-lon" step="0.0001" value="${V.cam.lon}"></div>
      <div class="row wide"><label>Azimut (°)</label><input type="number" id="v-az" step="1" min="0" max="359" value="${V.cam.az}"></div>
      <div class="row wide"><label>Champ horizontal (°)</label><input type="number" id="v-fov" step="1" min="10" max="180" value="${V.cam.fov}"></div>
    </div>
    <h3>Détecteur YOLO (local, Rust)</h3>
    <p class="note" id="v-model">Recherche du modèle…</p>
    <button class="btn small" id="v-import">Importer un .onnx…</button><input type="file" id="v-import-f" accept=".onnx" hidden>
    <div class="row"><label>Confiance min.</label><input type="range" id="v-conf" min="0.05" max="0.9" step="0.01" value="${V.conf}"><output id="v-conf-o"></output></div>
    <div class="row"><label>Seuil IoU (NMS)</label><input type="range" id="v-iou" min="0.1" max="0.9" step="0.05" value="${V.iou}"><output id="v-iou-o"></output></div>
    <div class="row"><label>Une image toutes les</label><input type="range" id="v-int" min="0.25" max="10" step="0.25" value="${V.interval}"><output id="v-int-o"></output></div>
    <button class="btn primary" id="v-run-yolo" disabled>Analyser avec YOLO</button>
    <h3>SAM 3.1 sur votre serveur</h3>
    <div class="row wide"><label>Adresse</label><input type="text" id="v-url" value="${V.settings.server_url}" placeholder="http://adresse-du-pc:8765"></div>
    <div class="row wide"><label>Jeton</label><input type="password" id="v-token" value="" placeholder="FIREWATCH_TOKEN"></div>
    <div style="display:flex;gap:8px;flex-wrap:wrap"><button class="btn small" id="v-save">Enregistrer</button><button class="btn small" id="v-test">Tester la connexion</button></div>
    <div id="v-health"></div>
    <div class="row wide"><label>Textes (prompts)</label><input type="text" id="v-prompts" value="${V.prompts}"></div>
    <div class="row"><label>SAM : 1 image / (s)</label><input type="range" id="v-samint" min="0.5" max="10" step="0.5" value="${V.samEvery}"><output id="v-samint-o"></output></div>
    <button class="btn primary" id="v-run-sam" disabled>Segmenter avec SAM 3.1</button>
    <div class="progress" id="v-prog" hidden><i></i></div><p class="note" id="v-status"></p>
  </div></aside>

  <section class="vpanel glass stagewrap">
    <div class="stage" id="v-stage"><div class="empty" id="v-empty"><b>Déposez une vidéo ou une photo de feu</b><br>YOLO l'analyse localement (Rust, CPU) ; SAM 3.1 segmente <i>fire</i>, <i>smoke</i> et <i>forest</i> sur votre PC serveur.<br><span style="color:var(--dim)">Les masques SAM et les boîtes YOLO se superposent à l'image.</span></div></div>
    <canvas id="vtimeline"></canvas>
  </section>

  <aside class="vpanel glass"><div class="pane" id="v-right">
    <h3>Alertes</h3>
    <div class="row"><label>Persistance</label><div style="grid-column:2/4;display:flex;gap:6px;align-items:center"><input type="number" id="v-ak" min="1" max="10" value="${V.alertK}" style="width:54px"> détections sur <input type="number" id="v-an" min="1" max="20" value="${V.alertN}" style="width:54px"> images</div></div>
    <div class="row"><label>Confiance alerte</label><input type="range" id="v-ac" min="0.1" max="0.9" step="0.01" value="${V.alertConf}"><output id="v-ac-o"></output></div>
    <div id="v-alerts"></div>
    <h3>Observations (heure · confiance)</h3>
    <div id="v-obs"></div>
    <div style="display:flex;gap:8px;margin-top:8px;flex-wrap:wrap"><button class="btn small" id="v-exp-json">Exporter JSON</button><button class="btn small" id="v-exp-csv">Exporter CSV</button></div>
    <p class="note" id="v-exp-msg"></p>
    <h3>Du pixel à la carte</h3>
    <p class="note">Une détection ne donne qu'une <b>direction</b> (la distance est inconnue) : elle n'est jamais traitée comme un front précis. Elle ne peut alimenter la prévision que si la caméra est connue et la confiance suffisante.</p>
    <div class="row"><label>Confiance min. carte</label><input type="range" id="v-gc" min="0.2" max="0.9" step="0.01" value="${V.geoConf}"><output id="v-gc-o"></output></div>
    <div class="row"><label>Distance du feu (km)</label><div style="grid-column:2/4;display:flex;gap:6px;align-items:center"><input type="number" id="v-d0" min="0.1" step="0.5" value="${V.dmin}" style="width:64px"> à <input type="number" id="v-d1" min="0.5" step="0.5" value="${V.dmax}" style="width:64px"></div></div>
    <div id="v-geo"></div>
    <button class="btn primary" id="v-forecast" disabled>Prévoir à 1 / 3 / 6 h depuis l'observation</button>
  </div></aside>`;

  const q = <T extends HTMLElement>(id: string) => root.querySelector(`#${id}`) as T;
  const stage = q("v-stage"), tlc = q<HTMLCanvasElement>("vtimeline");
  let media: HTMLVideoElement | HTMLImageElement | null = null;
  let ovc: HTMLCanvasElement | null = null;
  const maskCache = new Map<string, HTMLCanvasElement | "loading">();

  // ------------------------------------------------------------ réglages serveur et modèle
  api.getSettings().then((s) => { V.settings = s; q<HTMLInputElement>("v-url").value = s.server_url; q<HTMLInputElement>("v-token").value = s.token; });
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
  const readSettings = (): Settings => ({ ...V.settings, server_url: q<HTMLInputElement>("v-url").value.trim(), token: q<HTMLInputElement>("v-token").value });
  q("v-save").onclick = async () => { V.settings = readSettings(); await api.saveSettings(V.settings); q("v-health").innerHTML = `<p class="note good">Réglages enregistrés.</p>`; };
  q("v-test").onclick = async () => {
    V.settings = readSettings(); q("v-health").innerHTML = `<span class="spin"></span>connexion…`;
    try {
      const h = await api.remote<ServerHealth>("GET", V.settings, "/health"); V.health = h;
      const mod = h.models as Record<string, unknown>;
      q("v-health").innerHTML = `<table><tr><td>Moteur</td><td class="num"><b>${h.backend}</b>${h.backend === "mock" ? ` <span class="badge ember">masques factices</span>` : ""}</td></tr>
        <tr><td>GPU</td><td class="num">${h.cuda ? h.gpu : `<span class="bad">aucun (CUDA)</span>`}</td></tr><tr><td>Authentification</td><td class="num">${h.auth ? "jeton" : `<span class="mid">aucune</span>`}</td></tr>
        <tr><td>SAM 3 image · SAM 3.1 vidéo</td><td class="num">${mod.sam3_image ? "oui" : "non"} · ${mod.sam3_1_video ? "oui" : "non"}</td></tr></table>`;
      bus.setServerChip(true, `serveur : ${h.backend}${h.cuda ? " · GPU" : ""}`);
    } catch (e) { V.health = null; q("v-health").innerHTML = `<p class="note bad">${String((e as Error)?.message ?? e)}</p>`; bus.setServerChip(false, "serveur : injoignable"); }
    updateButtons();
  };

  // ------------------------------------------------------------ réglages
  const bindRange = (id: string, key: "conf" | "iou" | "interval" | "samEvery" | "alertConf" | "geoConf", fmt: (v: number) => string, after?: () => void) => {
    const i = q<HTMLInputElement>(id), o = q(`${id}-o`); const upd = () => { (V[key] as number) = Number(i.value); o.textContent = fmt(Number(i.value)); }; i.oninput = () => { upd(); after?.(); }; upd();
  };
  bindRange("v-conf", "conf", (v) => v.toFixed(2), () => refresh());
  bindRange("v-iou", "iou", (v) => v.toFixed(2));
  bindRange("v-int", "interval", (v) => `${v} s`);
  bindRange("v-samint", "samEvery", (v) => `${v} s`);
  bindRange("v-ac", "alertConf", (v) => v.toFixed(2), () => refresh());
  bindRange("v-gc", "geoConf", (v) => v.toFixed(2), () => refresh());
  q<HTMLInputElement>("v-ak").onchange = (e) => { V.alertK = Number((e.target as HTMLInputElement).value); refresh(); };
  q<HTMLInputElement>("v-an").onchange = (e) => { V.alertN = Number((e.target as HTMLInputElement).value); refresh(); };
  q<HTMLInputElement>("v-d0").onchange = (e) => { V.dmin = Number((e.target as HTMLInputElement).value); };
  q<HTMLInputElement>("v-d1").onchange = (e) => { V.dmax = Number((e.target as HTMLInputElement).value); };
  q<HTMLInputElement>("v-prompts").onchange = (e) => { V.prompts = (e.target as HTMLInputElement).value; };
  q<HTMLInputElement>("v-start").onchange = (e) => { V.startLocal = (e.target as HTMLInputElement).value; refresh(); };
  const camBox = q("v-cam-box");
  q<HTMLInputElement>("v-cam-known").onchange = (e) => { V.cam.known = (e.target as HTMLInputElement).checked; camBox.style.opacity = V.cam.known ? "1" : ".45"; camBox.style.pointerEvents = V.cam.known ? "auto" : "none"; refresh(); };
  const camField = (id: string, key: "lat" | "lon" | "az" | "fov") => { q<HTMLInputElement>(id).onchange = (e) => { V.cam[key] = Number((e.target as HTMLInputElement).value); refresh(); }; };
  camField("v-lat", "lat"); camField("v-lon", "lon"); camField("v-az", "az"); camField("v-fov", "fov");
  q<HTMLSelectElement>("v-cam-sel").onchange = (e) => {
    const c = init.cameras.find((x) => String(x.id) === (e.target as HTMLSelectElement).value); if (!c) return;
    V.cam.lat = c.lat; V.cam.lon = c.lon; V.cam.az = Math.round(c.direction ?? bearing(c.lon, c.lat, init.grid_point[0], init.grid_point[1]));
    q<HTMLInputElement>("v-lat").value = String(V.cam.lat); q<HTMLInputElement>("v-lon").value = String(V.cam.lon); q<HTMLInputElement>("v-az").value = String(V.cam.az); refresh();
  };

  // ------------------------------------------------------------ média
  q("v-pick").onclick = () => q<HTMLInputElement>("v-file").click();
  q<HTMLInputElement>("v-file").onchange = (e) => { const f = (e.target as HTMLInputElement).files?.[0]; if (f) loadMedia(f); };
  stage.addEventListener("dragover", (e) => e.preventDefault());
  stage.addEventListener("drop", (e) => { e.preventDefault(); const f = e.dataTransfer?.files?.[0]; if (f) loadMedia(f); });

  function loadMedia(f: File) {
    if (V.url) URL.revokeObjectURL(V.url);
    V.url = URL.createObjectURL(f); V.name = f.name; V.yolo = []; V.sam = null; V.selected = ""; maskCache.clear();
    stage.querySelectorAll("video,img,canvas.ov,.badge-alert,#v-empty").forEach((n) => n.remove());
    ovc = el("canvas", "ov"); ovc.className = "ov";
    if (f.type.startsWith("video")) {
      const v = document.createElement("video"); v.src = V.url; v.controls = true; v.muted = true; v.playsInline = true; V.kind = "video"; media = v;
      v.onloadedmetadata = () => { V.duration = v.duration; q("v-name").textContent = `${f.name} · ${n1(v.duration)} s · ${v.videoWidth}×${v.videoHeight}`; updateButtons(); layoutOverlay(); drawAll(); };
      v.ontimeupdate = () => drawAll(); v.onseeked = () => drawAll();
      v.addEventListener("play", function loop() { if (!v.paused && !v.ended) { drawAll(); requestAnimationFrame(loop); } });
    } else {
      const i = new Image(); i.src = V.url; V.kind = "image"; V.duration = 0; media = i;
      i.onload = () => { q("v-name").textContent = `${f.name} · ${i.naturalWidth}×${i.naturalHeight}`; updateButtons(); layoutOverlay(); drawAll(); };
    }
    stage.appendChild(media); stage.appendChild(ovc);
    refresh();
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
  const seek = (v: HTMLVideoElement, t: number) => new Promise<void>((res) => { const on = () => { v.removeEventListener("seeked", on); res(); }; v.addEventListener("seeked", on); v.currentTime = clamp(t, 0, Math.max(0, v.duration - 0.05)); });
  const times = (every: number, max: number) => { if (V.kind !== "video") return [0]; const out: number[] = []; for (let t = 0; t < V.duration && out.length < max; t += every) out.push(+t.toFixed(3)); return out; };

  // ------------------------------------------------------------ analyses
  const setStatus = (msg: string, pct?: number) => { q("v-status").innerHTML = msg; const p = q("v-prog"); p.hidden = pct === undefined; if (pct !== undefined) (p.firstElementChild as HTMLElement).style.width = `${pct}%`; };
  function updateButtons() {
    q<HTMLButtonElement>("v-run-yolo").disabled = !(media && V.status?.loaded) || V.running;
    q<HTMLButtonElement>("v-run-sam").disabled = !(media && V.health) || V.running;
  }
  q("v-run-yolo").onclick = async () => {
    if (!media) return; V.running = true; V.cancel = false; updateButtons(); V.yolo = [];
    const ts = times(V.interval, 300), prev = media instanceof HTMLVideoElement ? media.currentTime : 0;
    try {
      for (let i = 0; i < ts.length; i++) {
        if (V.cancel) break;
        if (media instanceof HTMLVideoElement) await seek(media, ts[i]);
        const g = grab(960); if (!g) break;
        V.yolo.push({ t: ts[i], d: await api.detect(g.b64, V.conf, V.iou) });
        setStatus(`YOLO : image ${i + 1} / ${ts.length}`, ((i + 1) / ts.length) * 100); if (i % 3 === 0) refresh();
      }
      setStatus(`YOLO terminé : ${V.yolo.length} image(s), ${V.yolo.reduce((a, x) => a + x.d.detections.length, 0)} détection(s).`);
    } catch (e) { setStatus(`<span class="bad">${String((e as Error)?.message ?? e)}</span>`); }
    if (media instanceof HTMLVideoElement) await seek(media, prev);
    V.running = false; updateButtons(); refresh();
  };
  q("v-run-sam").onclick = async () => {
    if (!media) return; V.running = true; V.cancel = false; updateButtons();
    const prompts = V.prompts.split(",").map((s) => s.trim()).filter(Boolean);
    try {
      if (V.kind === "image") {
        setStatus(`<span class="spin"></span>SAM 3.1 : image…`);
        const g = grab(1024)!; const r = await api.remote<SegImageResp>("POST", V.settings, "/v1/segment/image", { image_b64: g.b64, prompts, mask_scale: 0.5 });
        V.sam = { res: null, img: r }; setStatus(`SAM terminé (${n0(r.elapsed_ms)} ms, moteur ${r.model}).`);
      } else {
        const ts = times(V.samEvery, V.samMax), frames: string[] = [], prev = (media as HTMLVideoElement).currentTime;
        for (let i = 0; i < ts.length && !V.cancel; i++) { await seek(media as HTMLVideoElement, ts[i]); frames.push(grab(640)!.b64); setStatus(`Extraction des images : ${i + 1} / ${ts.length}`, ((i + 1) / ts.length) * 25); }
        await seek(media as HTMLVideoElement, prev);
        if (!V.cancel) {
          const { job_id } = await api.remote<{ job_id: string }>("POST", V.settings, "/v1/segment/video", { frames_b64: frames, times_s: ts, prompts, mask_scale: 0.35 });
          for (;;) {
            await new Promise((r) => setTimeout(r, 1000));
            const j = await api.remote<VideoJob>("GET", V.settings, `/v1/jobs/${job_id}`);
            setStatus(`SAM 3.1 sur le serveur : ${n0(j.progress * 100)} %`, 25 + j.progress * 75);
            if (j.status === "error") throw new Error(j.error ?? "erreur du serveur");
            if (j.status === "done" && j.result) { V.sam = { res: j.result, img: null }; break; }
            if (V.cancel) break;
          }
          setStatus(V.sam ? `SAM terminé : ${V.sam.res!.frames.length} images segmentées (moteur ${V.sam.res!.model}).` : "Annulé.");
        }
      }
    } catch (e) { setStatus(`<span class="bad">${String((e as Error)?.message ?? e)}</span>`); }
    V.running = false; updateButtons(); refresh();
  };

  // ------------------------------------------------------------ observations, alertes, géolocalisation
  function observations(): Obs[] {
    const out: Obs[] = [];
    for (const { t, d } of V.yolo) d.detections.forEach((x, k) => { if (x.score >= V.conf) out.push({ id: `y${t}-${k}`, t, source: "yolo", cls: x.name, conf: x.score, box: [x.x1, x.y1, x.x2, x.y2], frameW: d.width, frameH: d.height }); });
    const s = V.sam;
    if (s?.res) for (const f of s.res.frames) for (const o of f.objects) out.push({ id: `s${f.index}-${o.prompt}-${o.obj_id}`, t: f.t, source: "sam3.1", cls: o.prompt, conf: o.score, box: o.box as [number, number, number, number], frameW: s.res.width, frameH: s.res.height, areaFrac: o.area_frac });
    if (s?.img) for (const r of s.img.results) r.objects.forEach((o, k) => out.push({ id: `si-${r.prompt}-${k}`, t: 0, source: "sam3.1", cls: r.prompt, conf: o.score, box: o.box as [number, number, number, number], frameW: s.img!.width, frameH: s.img!.height, areaFrac: o.area_frac }));
    return out.sort((a, b) => a.t - b.t || b.conf - a.conf);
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
  function alerts(obs: Obs[]): { t: number; cls: string; hits: number }[] {
    const src = V.yolo.length ? "yolo" : "sam3.1", ts = [...new Set(obs.filter((o) => o.source === src).map((o) => o.t))];
    const grid = (src === "yolo" ? V.yolo.map((x) => x.t) : V.sam?.res?.frames.map((f) => f.t) ?? ts);
    const hit = grid.map((t) => obs.filter((o) => o.source === src && o.t === t && isEvent(o.cls) && o.conf >= V.alertConf));
    const out: { t: number; cls: string; hits: number }[] = []; let last = -1e9;
    for (let i = 0; i < grid.length; i++) {
      const win = hit.slice(Math.max(0, i - V.alertN + 1), i + 1).filter((h) => h.length);
      if (win.length >= V.alertK && grid[i] - last > V.alertN * V.interval + 1) { out.push({ t: grid[i], cls: hit[i][0]?.cls ?? win[win.length - 1][0].cls, hits: win.length }); last = grid[i]; }
    }
    return out;
  }
  const clock = (t: number) => { const d = new Date(Date.parse(V.startLocal + ":00Z") + t * 1000); return d.toISOString().slice(5, 10).split("-").reverse().join("/") + " " + d.toISOString().slice(11, 19); };

  function renderRight() {
    const obs = observations(), al = alerts(obs);
    q("v-alerts").innerHTML = al.length ? `<table>${al.map((a) => `<tr><td><span class="badge ember">ALERTE</span> ${clock(a.t)}</td><td class="num">${a.cls} · ${a.hits}/${V.alertN}</td></tr>`).join("")}</table>` : `<p class="note">${obs.length ? "Aucune alerte avec ces réglages." : "Lancez une analyse pour voir les alertes."}</p>`;
    const rows = [...obs].sort((a, b) => b.conf - a.conf).slice(0, 40).sort((a, b) => a.t - b.t);
    q("v-obs").innerHTML = rows.length ? `<table><tr><th>Heure</th><th>Classe</th><th class="num">Conf.</th><th>Géoloc.</th></tr>${rows.map((o) => {
      const g = geoOf(o), cls = g.usable ? "ok" : g.level === "direction" ? "low" : "none";
      return `<tr data-o="${o.id}" class="${o.id === V.selected ? "sel" : ""}" style="cursor:pointer"><td>${clock(o.t).slice(6)}<br><span style="color:var(--dim);font-size:10px">${o.source}</span></td><td><span style="color:${colorOf(o.cls)}">●</span> ${o.cls}${o.areaFrac != null ? ` <span style="color:var(--dim)">${n1(o.areaFrac * 100)} %</span>` : ""}</td><td class="num">${o.conf.toFixed(2)}</td><td><span class="geo ${cls}" title="${g.reason}">${g.usable ? "direction" : g.level === "direction" ? "faible" : "aucune"}</span></td></tr>`;
    }).join("")}</table><p class="note">${obs.length} observation(s) au total (40 plus sûres affichées).</p>` : `<p class="note">Aucune observation.</p>`;
    q("v-obs").querySelectorAll<HTMLElement>("tr[data-o]").forEach((r) => (r.onclick = () => { V.selected = r.dataset.o!; const o = obs.find((x) => x.id === V.selected); if (o && media instanceof HTMLVideoElement) media.currentTime = o.t; refresh(); }));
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
    for (const a of alerts(observations())) { c.fillStyle = "#ff3b30"; c.beginPath(); c.moveTo(x(a.t) - 5, 4); c.lineTo(x(a.t) + 5, 4); c.lineTo(x(a.t), 12); c.closePath(); c.fill(); }
    c.textAlign = "center"; c.fillStyle = "#8796a6"; for (let k = 0; k <= 5; k++) c.fillText(`${n0((dur * k) / 5)} s`, x((dur * k) / 5), H - 12);
    c.fillStyle = "#fff"; c.fillRect(x(now()) - 1, 8, 2, H - 38);
    c.textAlign = "left"; c.fillStyle = "#9fb4c7"; c.fillText("● fumée (YOLO)", L + 10, 9); c.fillStyle = "#ff6a3d"; c.fillText("● feu (YOLO)", L + 110, 9); c.fillStyle = "#8796a6"; c.fillText("barres : surface des masques SAM · ▼ alerte", L + 200, 9);
  }
  tlc.onclick = (e) => { if (!(media instanceof HTMLVideoElement)) return; const r = tlc.getBoundingClientRect(); media.currentTime = clamp(((e.clientX - r.left - 40) / (r.width - 50)) * V.duration, 0, V.duration); };
  const drawAll = () => { drawOverlay(); drawTimeline(); };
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
