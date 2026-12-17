import "./style.css";
import * as api from "./api";
import { Timeline } from "./charts";
import { MapView, type Basemap, type LayerKey } from "./mapview";
import { bus, type ToMapPayload } from "./bus";
import { initVideoView } from "./video";
import { initFranceView } from "./france";
import type { EnsView, FireEvent, ForecastResponse, Init, SimRequest, SimView, SpectralPayload } from "./types";
import {
  $, CLASS_COLORS, NEVER, at, dateOf, b64ToBytes, b64ToU16, classOf, clamp, compass, debounce, el, fmtDay, fmtFull, fmtHour,
  n0, n1, setOrigin, windAt, localToUtcHour,
} from "./util";

type View = "france" | "map" | "video";
interface Ui { kMul: number; windBias: number; windScale: number; lbMax: number; suppPct: number; fix: string; igOffset: number; cell: number; ensN: number }

let init: Init;
let homeInit: Promise<Init> | null = null;
let mounted = false;
let map: MapView;
let tl: Timeline;
let t = 0;                                     // minutes depuis l'origine de la zone
let playing = false;
let speed = 3;                                 // heures simulées par seconde
let mode: "sup" | "free" = "sup";
let scenario: "main" | "both" = "main";
let sup: SimView | null = null, free: SimView | null = null, ens: EnsView | null = null;
let basemap: Basemap = "dark";
let calib = { k: 1, supp: 0.03 };
let busy = 0;
let exposed: number[] = [];
let frameQueued = false;
let view: View = "france";
let spec: { p: SpectralPayload; bytes: Record<string, Uint8Array> } | null = null;
let specMode = "none";
let specThr = 0.27;
let specErr = "";
let fc: { resp: ForecastResponse; layers: Uint8Array[]; idx: number; label: string } | null = null;   // prévision 1 / 3 / 6 h affichée
const layerOn: Record<LayerKey, boolean> = { relief: true, fuel: false, communes: true, roads: true, cameras: false, events: true, smoke: true, sim: true, prob: false, mtg: false };
const ui: Ui = { kMul: 1, windBias: 0, windScale: 1, lbMax: 5, suppPct: 18, fix: "15-00", igOffset: 0, cell: 100, ensN: 200 };

const eventById = (id: string) => init.events.find((e) => e.id === id)!;
const mainEvent = () => init.events.find((e) => e.kind === "main")!;
const isCase = () => init.region.kind === "case";
const fixMin = () => {
  const f = init.events.find((e) => e.id === "fixation");
  if (!f || ui.fix === "none") return NEVER;
  return ui.fix === "14-12" ? f.t_min - 12 * 60 : ui.fix === "15-12" ? f.t_min + 12 * 60 : f.t_min;
};
const decodeSim = (r: Awaited<ReturnType<typeof api.simulate>>): SimView => ({ nx: r.nx, ny: r.ny, arrival: b64ToU16(r.arrival_b64), resp: r });
const decodeEns = (r: Awaited<ReturnType<typeof api.ensemble>>): EnsView => ({ nx: r.nx, ny: r.ny, layerMin: r.layer_min, layers: r.layers_b64.map(b64ToBytes), resp: r });

function buildReq(freeBurn: boolean): SimRequest {
  const a6 = mainEvent(), fa = init.events.find((e) => e.id === "faisanderie");
  const ignitions = [{ lon: a6.lon!, lat: a6.lat!, t_min: a6.t_min + ui.igOffset }];
  if (scenario === "both" && fa) ignitions.push({ lon: fa.lon!, lat: fa.lat!, t_min: fa.t_min });
  return {
    cell_m: ui.cell, ignitions, k: calib.k * ui.kMul, wind_bias_deg: ui.windBias, wind_scale: ui.windScale, lb_max: ui.lbMax,
    supp_from_min: init.default_params.supp_from_min, supp_factor: (ui.suppPct / 100) ** 2, fix_min: fixMin(), free: freeBurn, ens: { n: ui.ensN },
  };
}

// ---------------------------------------------------------------- démarrage
export async function start() {
  try {
    bus.setServerChip = (ok, text) => { const c = $("#srv-chip"); (c.firstElementChild as HTMLElement).style.background = ok === null ? "var(--dim)" : ok ? "var(--teal)" : "var(--ember2)"; c.lastElementChild!.textContent = text; };
    bus.toMap = (p) => { void openCase().then(() => runForecast(p)); };
    buildTopbar();
    initFranceView($("#view-france"), { simulateHere: (lon, lat, tLocal) => void goRegion(lon, lat, tLocal), openCase: () => void openCase(), toast, openLink });
    bindKeys();
    switchView("france");
    $("#splash").classList.add("hide");
    setTimeout(() => $("#splash").remove(), 500);
    // le cas d'étude (données IGN, ERA5…) se charge en arrière-plan : la carte de France reste utilisable
    setBusy(1, "données du cas d'étude");
    homeInit = api.init((pct) => setBusy(0, `cas d'étude ${n0(pct)} %`));
    homeInit.then((first) => { if (!mounted) setOrigin(first); initVideoView($("#view-video"), { init: first, getT: () => (mounted ? t : first.events.find((e) => e.kind === "main")!.t_min + 210) }); })
      .catch((e) => toast(`<b>Cas d'étude indisponible</b><br>${String((e as Error)?.message ?? e)}`))
      .finally(() => setBusy(-1));
  } catch (e) {
    const err = $("#splash-err"); err.hidden = false; err.textContent = String((e as Error)?.message ?? e);
    $("#splash-msg").textContent = "Échec du chargement";
  }
}

/** Ouvre l'espace Fontainebleau (monté au premier affichage, quand la carte a sa taille réelle). */
async function openCase() {
  switchView("map");
  if (mounted && isCase()) return;
  showLoading("Fontainebleau, juillet 2026", "Lecture des données (IGN, ERA5, combustibles)");
  try { await mountRegion(await homeInit!); }
  catch (e) { toast(`<b>Chargement impossible</b><br>${String((e as Error)?.message ?? e)}`); }
  finally { hideLoading(); }
}

/** (Re)construit l'espace « carte et propagation » pour une zone : cas d'étude ou zone libre. */
async function mountRegion(newInit: Init) {
  if (playing) togglePlay(false);
  map?.destroy();
  fc = null; sup = null; free = null; ens = null; spec = null; specMode = "none"; specErr = ""; exposed = []; mode = "sup"; scenario = "main"; busy = Math.max(0, busy);
  init = newInit; setOrigin(init); mounted = true;
  calib = { k: init.default_params.k, supp: init.default_params.supp_factor };
  Object.assign(ui, { kMul: 1, windBias: 0, windScale: 1, lbMax: 5, suppPct: Math.round(Math.sqrt(calib.supp) * 100), fix: "15-00", igOffset: 0, cell: 100, ensN: 200 });
  Object.assign(layerOn, { relief: true, fuel: false, communes: true, roads: true, cameras: false, events: true, smoke: true, sim: true, prob: false });
  t = clamp(mainEvent().t_min + (isCase() ? 210 : 180), 0, init.hours * 60 - 1);
  buildRegionPanels();
  map = new MapView("map", init);
  map.onEvent = (ev) => selectEvent(ev);
  map.onCommune = (name, id, pop) => {
    const sv = sup?.resp.communes.find((c) => c.id === id), ev = ens?.resp.communes.find((c) => c.id === id);
    const eta = ev ? `arrivée médiane ${fmtFull(ev.eta[1])} (P = ${n0(ev.p_touch * 100)} %)` : sv ? `atteinte vers ${fmtFull(sv.eta_min)}` : "non atteinte dans la simulation";
    toast(`<b>${name}</b> · ${n0(pop)} hab.<br>${eta}`);
  };
  tl = new Timeline($("#chart") as HTMLCanvasElement, init, $("#tip"));
  tl.onTime = (m) => setTime(m);
  await map.ready;
  map.setBasemap(basemap);
  for (const k of Object.keys(layerOn) as LayerKey[]) map.setVisible(k, layerOn[k]);
  setTime(t);
  await runSims();
  if (isCase()) void loadSpectral(specThr); else paintSpectralMode();
  void runEns();
}

/** Zone libre : charge la zone autour d'un point (heure locale de Paris, vide = maintenant) puis affiche la carte. */
async function goRegion(lon: number, lat: number, tLocal: string) {
  showLoading("Préparation de la zone", "Données IGN, relief et météo");
  try {
    const tUtc = tLocal ? localToUtcHour(tLocal) : "";
    const r = await api.regionInit(lon, lat, tUtc, (pct, m) => setLoading(pct, m));
    switchView("map");
    await mountRegion(r);
  } catch (e) { toast(`<b>Zone impossible</b><br>${String((e as Error)?.message ?? e)}`); }
  finally { hideLoading(); }
}

function showLoading(title: string, msg: string) {
  const m = $("#modal"); m.hidden = false;
  m.innerHTML = `<div class="box" style="width:min(480px,92vw)"><h2>${title}</h2><div class="progress"><i id="ld-bar"></i></div><p class="note" id="ld-msg">${msg}</p></div>`;
  m.onclick = null;
}
function setLoading(pct: number, msg: string) {
  const b = document.getElementById("ld-bar"), t2 = document.getElementById("ld-msg");
  if (b && pct >= 0) b.style.width = `${pct}%`; if (t2) t2.textContent = msg;
}
function hideLoading() { $("#modal").hidden = true; $("#modal").innerHTML = ""; }

// ---------------------------------------------------------------- structure de l'interface
function buildTopbar() {
  $("#topbar").innerHTML = `
    <div class="brand"><div class="logo"></div><b>FireWatch</b></div>
    <nav class="nav" id="nav">
      <button data-view="france" title="Feux, points chauds et image satellite au fil du temps">France</button>
      <button data-view="map" title="Simulation calibrée et prévision 1 / 3 / 6 h">Fontainebleau 2026</button>
      <button data-view="video" title="YOLO et SAM 3.1 sur une vidéo ou une photo">Détection vidéo</button>
    </nav>
    <div class="spacer"></div>
    <span class="chip" id="busy"><i class="dot"></i><span>prêt</span></span>
    <span class="chip" id="srv-chip" title="Serveur d'inférence SAM 3.1"><i class="dot" style="background:var(--dim)"></i><span>SAM 3.1 : non connecté</span></span>
    <button class="btn small" id="btn-cards" title="Fournisseur, licence, couverture, résolution et limites de chaque source">Fiches de données</button>`;
  $("#nav").querySelectorAll<HTMLButtonElement>("button").forEach((b) => (b.onclick = () => (b.dataset.view === "map" ? void openCase() : switchView(b.dataset.view as View))));
  $("#btn-cards").onclick = () => void showDataCards();
}

function buildRegionPanels() {
  const c = isCase();
  $("#bottom").innerHTML = `
    <div class="tl-ctrl">
      <div class="now" id="clock">--<small>--</small></div>
      <div class="row2"><button class="btn icon" id="play" title="Lecture / pause (espace)">▶</button>
        <select id="speed" title="Vitesse"><option value="1">1 h/s</option><option value="3" selected>3 h/s</option><option value="6">6 h/s</option><option value="12">12 h/s</option></select></div>
      <select id="goto" title="Aller à un moment clé"><option value="">Aller à…</option>${init.events.filter((e) => e.kind !== "earlier").map((e) => `<option value="${e.id}">${fmtFull(e.t_min)} · ${e.label.split(":")[0]}</option>`).join("")}</select>
    </div>
    <canvas id="chart"></canvas>`;
  $("#maptools").innerHTML = `<button class="btn icon float" id="fold" title="Masquer / afficher le panneau">☰</button><button class="btn small float" id="b-layers">Couches</button>`;
  $("#left").innerHTML = `
    <h2>${c ? "Fontainebleau, juillet 2026" : init.region.name}</h2>
    <p class="note" style="margin-top:2px">${c ? "Simulation calée sur les surfaces rapportées, validée par la cicatrice Sentinel-2." : `<span class="mid">Zone libre, simulation non calibrée</span> : coefficients FBP par défaut, sans lutte. Ordres de grandeur seulement.`}</p>
    <h3 id="sit-h">Situation</h3>
    <div class="stats">
      <div class="stat"><div class="l">Température</div><div class="v" id="k-t">--</div></div>
      <div class="stat"><div class="l">Humidité</div><div class="v" id="k-rh">--</div></div>
      <div class="stat"><div class="l">Vent</div><div class="v" id="k-w">--</div><div class="s" id="k-w2"></div></div>
      <div class="stat"><div class="l">FWI</div><div class="v" id="k-fwi">--</div><div class="s" id="k-fwi2"></div></div>
    </div>
    <div class="dangerbar" id="g-scale"></div>
    <table style="margin-top:8px"><tr><td>Surface simulée${c ? " (avec lutte)" : ""}</td><td class="num"><b id="k-area">--</b> ha</td></tr>
      <tr><td>Communes atteintes</td><td class="num" id="k-com">--</td></tr><tr id="k-obs-row"><td>Observation la plus proche</td><td class="num" id="k-obs">--</td></tr></table>
    <h3>Simulation</h3>
    <div class="seg" id="mode"><button data-m="sup" class="on">Avec lutte</button><button data-m="free">Feu libre</button></div>
    ${c ? `<div class="seg" id="scen" style="margin-top:6px"><button data-s="main" class="on">Foyer principal</button><button data-s="both">Deux foyers</button></div>` : ""}
    <div style="display:flex;gap:6px;margin-top:8px;flex-wrap:wrap"><button class="btn primary" id="b-ens">Ensemble de ${ui.ensN} membres</button>${c ? `<button class="btn" id="b-cal">Recaler</button>` : ""}</div>
    <p class="note" id="sim-info"></p>
    <details id="adv"><summary>Paramètres du modèle</summary><div id="params"></div></details>
    <h3>Prévision à 1, 3 et 6 h</h3>
    <p class="note">L'état simulé à l'instant affiché est figé ; vent, vitesse et lutte varient sur ${ui.ensN} membres. La carte montre la probabilité d'être touché, distincte de l'état observé.</p>
    <div class="seg" id="fc-h"><button data-i="0">+1 h</button><button data-i="1" class="on">+3 h</button><button data-i="2">+6 h</button></div>
    <div style="display:flex;gap:6px;margin-top:8px"><button class="btn primary" id="b-fc">Prévoir depuis l'instant affiché</button><button class="btn" id="b-fc-x">Effacer</button></div>
    <div id="fc-res"></div>
    ${c ? `<h3>Contrôle sur les observations</h3><div id="checks"></div><h3>Validation Sentinel-2</h3><div id="spec-val"></div>` : ""}
    <h3>Communes exposées</h3><div id="communes"></div>`;
  const g = $("#g-scale"); [5.2, 6, 10.1, 16.7, 12, 20].forEach((w, i) => { const s = el("i"); s.style.flex = String(w); s.style.background = CLASS_COLORS[i]; g.appendChild(s); });
  const mk = el("div", "mark"); mk.id = "g-mark"; g.appendChild(mk);

  $("#play").onclick = () => togglePlay();
  ($("#speed") as HTMLSelectElement).onchange = (e) => (speed = Number((e.target as HTMLSelectElement).value));
  ($("#goto") as HTMLSelectElement).onchange = (e) => { const v = (e.target as HTMLSelectElement).value; if (v) selectEvent(eventById(v)); (e.target as HTMLSelectElement).value = ""; };
  $("#fold").onclick = () => { $("#view-map").classList.toggle("collapsed"); setTimeout(() => map?.resize(), 30); };
  $("#b-layers").onclick = () => toggleLayersCard();
  $("#left").querySelectorAll<HTMLButtonElement>("#mode button").forEach((b) => (b.onclick = () => { mode = b.dataset.m as "sup" | "free"; segOn("#mode", b); queueFrame(); renderSimResults(); }));
  $("#left").querySelectorAll<HTMLButtonElement>("#scen button").forEach((b) => (b.onclick = () => { scenario = b.dataset.s as "main" | "both"; segOn("#scen", b); rerun(); }));
  $("#b-ens").onclick = () => void runEns();
  if (c) $("#b-cal").onclick = () => void recalibrate();
  $("#b-fc").onclick = () => void runForecast();
  $("#b-fc-x").onclick = () => clearForecast();
  $("#left").querySelectorAll<HTMLButtonElement>("#fc-h button").forEach((b) => (b.onclick = () => { if (fc) fc.idx = Number(b.dataset.i); segOn("#fc-h", b); queueFrame(); renderForecast(); }));
  renderParams();
}
const segOn = (sel: string, b: HTMLElement) => document.querySelectorAll(`${sel} button`).forEach((x) => x.classList.toggle("on", x === b));

function renderParams() {
  const c = isCase();
  const sl = (id: string, label: string, min: number, max: number, step: number, val: number) =>
    `<div class="row"><label for="${id}">${label}</label><input type="range" id="${id}" min="${min}" max="${max}" step="${step}" value="${val}"><output id="${id}-o"></output></div>`;
  $("#params").innerHTML = `
    <p class="note">Temps de parcours minimal sur grille de 100 m : ellipse FBP, vent et humidité du combustible horaires (ERA5), combustibles BD Forêt, pente RGE ALTI.</p>
    ${sl("p-k", c ? "Vitesse (× calage)" : "Vitesse (× FBP)", 0.4, 2.5, 0.05, ui.kMul)}
    ${sl("p-bias", "Direction du vent", -40, 40, 1, ui.windBias)}
    ${sl("p-ws", "Vitesse du vent", 0.5, 1.6, 0.05, ui.windScale)}
    ${sl("p-lb", "Rapport L/l max", 2, 8, 0.5, ui.lbMax)}
    ${c ? sl("p-supp", "Efficacité lutte", 0, 100, 1, ui.suppPct) : ""}
    ${sl("p-ig", "Heure d'allumage", -120, 120, 10, ui.igOffset)}
    ${c ? `<div class="row wide"><label>Fixation</label><select id="p-fix"><option value="14-12">14/07 12 h</option><option value="15-00">15/07 00 h</option><option value="15-12">15/07 12 h</option><option value="none">aucune</option></select></div>` : ""}
    <div class="row wide"><label>Résolution</label><select id="p-cell"><option value="100">100 m (rapide)</option><option value="50">50 m (précis)</option></select></div>
    <button class="btn small" id="b-reset" style="margin-top:4px">Réinitialiser</button>`;
  if (c) ($("#p-fix") as HTMLSelectElement).value = ui.fix;
  ($("#p-cell") as HTMLSelectElement).value = String(ui.cell);
  const bindRange = (id: string, key: keyof Ui, fmt: (v: number) => string) => {
    const i = $(`#${id}`) as HTMLInputElement, o = $(`#${id}-o`);
    const upd = () => { (ui[key] as number) = Number(i.value); o.textContent = fmt(Number(i.value)); };
    i.oninput = () => { upd(); rerun(); }; upd();
  };
  bindRange("p-k", "kMul", (v) => `×${v.toFixed(2)}`); bindRange("p-bias", "windBias", (v) => `${v > 0 ? "+" : ""}${v}°`); bindRange("p-ws", "windScale", (v) => `×${v.toFixed(2)}`);
  bindRange("p-lb", "lbMax", (v) => `${v}`); if (c) bindRange("p-supp", "suppPct", (v) => `${n1((v / 100) ** 2 * 100)} %`);
  bindRange("p-ig", "igOffset", (v) => `${v > 0 ? "+" : ""}${v} min`);
  if (c) ($("#p-fix") as HTMLSelectElement).onchange = (e) => { ui.fix = (e.target as HTMLSelectElement).value; rerun(); };
  ($("#p-cell") as HTMLSelectElement).onchange = (e) => { ui.cell = Number((e.target as HTMLSelectElement).value); rerun(); };
  $("#b-reset").onclick = () => { Object.assign(ui, { kMul: 1, windBias: 0, windScale: 1, lbMax: 5, suppPct: Math.round(Math.sqrt(calib.supp) * 100), fix: "15-00", igOffset: 0, cell: 100 }); renderParams(); rerun(); };
}

/** Carte des couches, posée sur la carte (fond, données, analyse, Sentinel-2). */
function toggleLayersCard() {
  const old = document.getElementById("layers-card"); if (old) { old.remove(); return; }
  const card = el("div", "mapcard"); card.id = "layers-card"; card.style.cssText = "top:48px;left:10px;width:270px;max-height:calc(100% - 60px);overflow:auto";
  const tg = (key: LayerKey, label: string, sub = "") => `<label class="toggle"><input type="checkbox" data-layer="${key}" ${layerOn[key] ? "checked" : ""}><span class="sw"></span><span class="lab">${label}${sub ? `<br><span class="sub">${sub}</span>` : ""}</span></label>`;
  const present = new Set(b64ToBytes(init.fuel.b64));
  card.innerHTML = `
    <div class="seg" id="bm"><button data-b="dark">Sombre</button><button data-b="plan">Plan IGN</button><button data-b="ortho">Photo IGN</button></div>
    <h3>Modèle</h3>${tg("sim", "Propagation simulée", "front récent clair, braises sombres")}${tg("prob", "Probabilité (ensemble ou prévision)")}${tg("smoke", "Couloir de fumée", "vent ERA5 de l'heure")}${tg("events", "Foyers rapportés")}
    <h3>Données</h3>${tg("relief", "Relief", "RGE ALTI")}${tg("fuel", "Combustibles", "BD Forêt V2 et BD CARTO")}
    <div id="fuel-legend" style="display:${layerOn.fuel ? "grid" : "none"};grid-template-columns:1fr 1fr;gap:2px 8px;margin:2px 0 4px 38px">${init.fuel_names.map((n, i) => present.has(i) && i ? `<span style="font-size:10.5px;color:var(--muted)"><i style="display:inline-block;width:9px;height:9px;border-radius:2px;background:rgb(${init.fuel_colors[i].join(",")})"></i> ${n}</span>` : "").join("")}</div>
    ${tg("mtg", "Météosat MTG, 10 min", "température du feu (3,8 µm) à l'heure affichée ; depuis août 2025")}
    ${tg("communes", "Communes")}${tg("roads", "Routes")}${tg("cameras", "Caméras OSM", `${init.cameras.length} points de vidéosurveillance`)}
    ${isCase() ? `<h3>Sentinel-2</h3><select id="spec-mode" style="width:100%">${SPEC_MODES.map(([k, l]) => `<option value="${k}" ${k === specMode ? "selected" : ""}>${l}</option>`).join("")}</select>
    <div class="row wide" style="margin-top:6px"><label>Seuil dNBR</label><select id="spec-thr">${[0.15, 0.2, 0.27, 0.35].map((v) => `<option value="${v}" ${v === specThr ? "selected" : ""}>${v}</option>`).join("")}</select></div><p class="note" id="spec-note"></p>` : ""}`;
  $("#view-map .mapcell").appendChild(card);
  card.querySelectorAll<HTMLButtonElement>("#bm button").forEach((b) => { b.classList.toggle("on", b.dataset.b === basemap); b.onclick = () => { basemap = b.dataset.b as Basemap; map.setBasemap(basemap); segOn("#bm", b); }; });
  card.querySelectorAll<HTMLInputElement>("input[data-layer]").forEach((i) => (i.onchange = () => {
    const k = i.dataset.layer as LayerKey; layerOn[k] = i.checked; map.setVisible(k, i.checked);
    if (k === "fuel") ($("#fuel-legend") as HTMLElement).style.display = i.checked ? "grid" : "none";
    if (k === "prob") queueFrame();
  }));
  if (isCase()) {
    ($("#spec-mode") as HTMLSelectElement).onchange = (e) => { specMode = (e.target as HTMLSelectElement).value; paintSpectralMode(); };
    ($("#spec-thr") as HTMLSelectElement).onchange = (e) => { specThr = Number((e.target as HTMLSelectElement).value); void loadSpectral(specThr); };
  }
  paintSpectralMode();
}

function switchView(v: View) {
  view = v;
  for (const k of ["france", "map", "video"] as View[]) ($(`#view-${k}`) as HTMLElement).hidden = k !== v;
  $("#nav").querySelectorAll<HTMLButtonElement>("button").forEach((b) => b.classList.toggle("on", b.dataset.view === v));
  if (v === "map") { map?.resize(); queueFrame(); } else if (playing) togglePlay(false);
  window.dispatchEvent(new CustomEvent("fw:view", { detail: v }));
}

function setBusy(delta: number, label = "") {
  busy = Math.max(0, busy + delta); const c = $("#busy"); c.classList.toggle("warn", busy > 0);
  c.lastElementChild!.innerHTML = busy > 0 ? `<span class="spin"></span>${label || "calcul"}` : "prêt";
}
function toast(html: string) {
  const n = el("div", "toast", html); document.body.appendChild(n); setTimeout(() => n.remove(), 5500);
}
function openLink(url: string) {
  if (api.isDesktop) import("@tauri-apps/plugin-opener").then((m) => m.openUrl(url)); else window.open(url, "_blank");
}

// ---------------------------------------------------------------- temps et lecture
function setTime(v: number) { t = clamp(v, 0, init.hours * 60 - 1); tl?.setTime(t); queueFrame(); }
function queueFrame() { if (mounted && !frameQueued) { frameQueued = true; requestAnimationFrame(() => { frameQueued = false; frame(); }); } }
let last = 0;
function loop(ts: number) {
  if (!playing) return;
  const dt = Math.min(0.1, (ts - last) / 1000); last = ts;
  const nt = t + dt * speed * 60;
  if (nt >= init.hours * 60 - 1) { setTime(init.hours * 60 - 1); togglePlay(false); return; }
  setTime(nt); requestAnimationFrame(loop);
}
function togglePlay(on = !playing) {
  playing = on; const b = document.getElementById("play"); if (b) b.textContent = on ? "❚❚" : "▶";
  if (on) { if (t >= init.hours * 60 - 2) setTime(0); last = performance.now(); requestAnimationFrame(loop); }
}
function bindKeys() {
  window.addEventListener("keydown", (e) => {
    if (view !== "map" || !mounted || ["INPUT", "SELECT"].includes((e.target as HTMLElement).tagName)) return;
    if (e.code === "Space") { e.preventDefault(); togglePlay(); }
    else if (e.code === "ArrowRight") setTime(t + (e.shiftKey ? 360 : 60));
    else if (e.code === "ArrowLeft") setTime(t - (e.shiftKey ? 360 : 60));
  });
}
function selectEvent(ev: FireEvent) {
  setTime(ev.t_min + (ev.kind === "info" ? 0 : 30));
  if (ev.lon != null && ev.lat != null) map.flyTo(ev.lon, ev.lat, 11.3);
  toast(`<b>${fmtFull(ev.t_min)}${ev.uncertain_time ? " (heure estimée)" : ""}</b><br>${ev.label}${ev.area_ha ? ` · ${n1(ev.area_ha)} ha` : ""}<br><span style="color:var(--muted)">${ev.note}</span>`);
}

// ---------------------------------------------------------------- image : tout ce qui dépend de t
function frame() {
  const v = mode === "sup" ? sup : free;
  map.paintSim(v, t);
  map.setMtgTime(dateOf(t));
  if (layerOn.prob) { if (fc) map.paintProbBytes(fc.resp.nx, fc.resp.ny, fc.layers[fc.idx]); else map.paintProb(ens, t); }
  map.setEventsTime(t, fixMin());
  const w = init.weather, [ws, wd] = windAt(w.wind_ms, w.wind_dir, t);
  const cones = init.events.filter((e) => e.lon != null && ["main", "secondary", "resume"].includes(e.kind) && t >= e.t_min && t < fixMin())
    .map((e) => ({ lon: e.lon!, lat: e.lat!, windFrom: wd, speed: ws }));
  map.setSmoke(cones);
  updateExposure();
  $("#clock").innerHTML = `${fmtHour(t)}<small>${fmtDay(t)}</small>`;
  renderSituation(ws, wd);
}

function updateExposure() {
  const m = new Map<number, number>();
  if (layerOn.prob && ens) ens.resp.communes.forEach((c) => m.set(c.id, c.p_touch));
  else { const v = mode === "sup" ? sup : free; v?.resp.communes.forEach((c) => { if (c.eta_min <= t) m.set(c.id, 1); }); }
  const key = [...m.keys()].join(",");
  if (key === (updateExposure as unknown as { k?: string }).k) return;
  (updateExposure as unknown as { k?: string }).k = key;
  map.setExposure(m, exposed); exposed = [...m.keys()];
}

function renderSituation(ws: number, wd: number) {
  const w = init.weather, th = init.class_thresholds;
  const T = at(w.temp, t), RH = at(w.rh, t), fwi = at(w.fwi, t), cls = classOf(fwi, th), col = CLASS_COLORS[cls];
  $("#sit-h").textContent = `Situation · ${fmtDay(t)} ${fmtHour(t)}`;
  $("#k-t").innerHTML = `${n1(T)}<small> °C</small>`;
  $("#k-rh").innerHTML = `${n0(RH)}<small> %</small>`;
  $("#k-w").innerHTML = `${n1(ws)}<small> m/s</small>`; $("#k-w2").textContent = `de ${compass(wd)} (${n0(wd)}°)`;
  $("#k-fwi").innerHTML = `<span style="color:${col}">${n1(fwi)}</span>`; $("#k-fwi2").textContent = init.class_names[cls];
  $("#g-mark").style.left = `calc(${clamp(fwi / 70, 0, 1) * 100}% - 1px)`;
  const s = mode === "sup" ? sup : free, reached = s?.resp.communes.filter((c) => c.eta_min <= t) ?? [];
  $("#k-area").textContent = s ? n0(at(s.resp.area_h, t)) : "--";
  $("#k-com").textContent = `${reached.length}${reached.length ? ` (${reached.slice(0, 2).map((c) => c.name).join(", ")}${reached.length > 2 ? "…" : ""})` : ""}`;
  const nearest = init.references.map((r) => ({ r, d: Math.abs(r.t_min - t) })).sort((a, b) => a.d - b.d)[0];
  ($("#k-obs-row") as HTMLElement).hidden = !nearest || nearest.d > 360;
  if (nearest) $("#k-obs").innerHTML = `<span class="badge teal">${n0(nearest.r.area_ha)} ha · ${fmtHour(nearest.r.t_min)}</span>`;
}

// ---------------------------------------------------------------- Sentinel-2
const SPEC_MODES: [string, string][] = [["none", "Aucune couche"], ["ndvi", "NDVI avant le feu (8/07)"], ["ndmi", "NDMI avant le feu (8/07)"], ["dnbr_mid", "dNBR 13/07 (feu en cours)"], ["dnbr_post", "dNBR 20/07"],
  ["burnt_post", "Cicatrice observée 20/07"], ["agree_mid", "Accord simulation / cicatrice 13/07"], ["agree_post", "Accord simulation / cicatrice 20/07"]];
const SPEC_HELP: Record<string, string> = {
  ndvi: "Vert foncé : végétation dense ; beige : sol nu ou champ moissonné.", ndmi: "Rouge : sec ; bleu : humide (indice corrélé à l'eau de la végétation).",
  dnbr_mid: "Jaune à rouge : forte baisse du NBR. La fumée fausse cette date.", dnbr_post: "Jaune à rouge : forte baisse du NBR entre le 8 et le 20 juillet.",
  burnt_post: "Rouge : dNBR au-dessus du seuil. Les moissons apparaissent aussi (la validation ne garde que la forêt).",
  agree_mid: "Vert : observé et simulé ; orange : simulé seulement ; bleu : observé seulement.", agree_post: "Vert : observé et simulé ; orange : simulé seulement ; bleu : observé seulement.",
};
const ramp = (v: number, stops: [number, number[]][]): number[] => {
  if (v <= stops[0][0]) return stops[0][1]; for (let i = 1; i < stops.length; i++) if (v <= stops[i][0]) { const [a, ca] = stops[i - 1], [b, cb] = stops[i], f = (v - a) / (b - a); return ca.map((c, k) => c * (1 - f) + cb[k] * f); } return stops[stops.length - 1][1];
};
function paintSpectralMode() {
  if (!mounted) return;
  const note = document.getElementById("spec-note");
  if (!spec) { map.paintSpectral(init.domain.nx, init.domain.ny, null); if (note) note.innerHTML = specErr ? `<span class="mid">${specErr}</span>` : ""; return; }
  if (note) note.textContent = SPEC_HELP[specMode] ?? "Scènes Sentinel-2 L2A du 8, 13 et 20 juillet (Copernicus).";
  const { nx, ny } = init.domain, out = new Uint8ClampedArray(nx * ny * 4), raw = spec.bytes[specMode];
  if (specMode === "none" || !raw) { map.paintSpectral(nx, ny, null); return; }
  const rng = spec.p.meta.ranges;
  for (let i = 0; i < nx * ny; i++) {
    const b = raw[i]; if (b === 0 && !specMode.startsWith("agree")) continue;
    let c: number[] | null = null, a = 200;
    if (specMode === "ndvi") c = ramp(rng.ndvi[0] + ((b - 1) / 253) * (rng.ndvi[1] - rng.ndvi[0]), [[0, [178, 140, 92]], [0.3, [214, 200, 120]], [0.6, [120, 170, 70]], [0.9, [20, 110, 50]]]);
    else if (specMode === "ndmi") c = ramp(rng.ndmi[0] + ((b - 1) / 253) * (rng.ndmi[1] - rng.ndmi[0]), [[-0.2, [200, 60, 40]], [0.05, [240, 190, 70]], [0.3, [90, 170, 200]], [0.6, [30, 80, 190]]]);
    else if (specMode.startsWith("dnbr")) { const v = rng.dnbr[0] + ((b - 1) / 253) * (rng.dnbr[1] - rng.dnbr[0]); if (v < 0.1) continue; c = ramp(v, [[0.1, [255, 240, 120]], [0.27, [255, 170, 40]], [0.66, [230, 50, 30]], [1.2, [110, 10, 40]]]); }
    else if (specMode === "burnt_post") { if (b !== 2) continue; c = [255, 70, 40]; }
    else if (specMode.startsWith("agree")) { if (b === 0) continue; c = b === 1 ? [60, 220, 120] : b === 2 ? [255, 130, 50] : [80, 150, 255]; a = 215; }
    if (!c) continue; out[i * 4] = c[0]; out[i * 4 + 1] = c[1]; out[i * 4 + 2] = c[2]; out[i * 4 + 3] = a;
  }
  map.paintSpectral(nx, ny, out);
}
async function loadSpectral(thr: number) {
  try {
    const p = await api.spectral(thr);
    spec = { p, bytes: { ndvi: b64ToBytes(p.ndvi.b64), ndmi: b64ToBytes(p.ndmi.b64), dnbr_mid: b64ToBytes(p.dnbr_mid.b64), dnbr_post: b64ToBytes(p.dnbr_post.b64), burnt_mid: b64ToBytes(p.burnt_mid.b64), burnt_post: b64ToBytes(p.burnt_post.b64), agree_mid: b64ToBytes(p.agree_mid.b64), agree_post: b64ToBytes(p.agree_post.b64) } };
    specErr = "";
  } catch (e) { spec = null; specErr = String((e as Error)?.message ?? e); }
  paintSpectralMode(); renderSpecVal();
}
function renderSpecVal() {
  const box = document.getElementById("spec-val"); if (!box) return;
  if (!spec) { box.innerHTML = `<p class="note">${specErr || "Chargement"}<br>Données : <code>python python/sentinel2_fire.py</code></p>`; return; }
  const v = spec.p.validation, row = (label: string, s: typeof v.mid) => `<tr><td>${label}</td><td class="num">${n0(s.obs_ha)}</td><td class="num">${n0(s.sim_ha)}</td><td class="num">${s.iou.toFixed(2)}</td><td class="num"><b>${s.auc.toFixed(2)}</b></td></tr>`;
  box.innerHTML = `<table><tr><th>Date</th><th class="num">Obs. ha</th><th class="num">Sim. ha</th><th class="num">IoU</th><th class="num">AUC</th></tr>
    ${row("13/07*", v.mid)}${row("20/07", v.post)}</table>
    <p class="note">Forêt seulement, dNBR &gt; ${v.threshold}, ${v.n_members} membres, deux foyers. AUC : la probabilité d'ensemble classe-t-elle les cellules brûlées avant les autres (0,5 = hasard) ? * fumée, date peu fiable.</p>`;
}

// ---------------------------------------------------------------- calculs
const rerun = debounce(() => { ens = null; clearForecast(); tl.setData(sup, free, null); map.paintProb(null, t); void runSims(); }, 140);
let simSeq = 0;
async function runSims() {
  const my = ++simSeq; setBusy(1);
  try {
    const [a, b] = await Promise.all([api.simulate(buildReq(false)), api.simulate(buildReq(true))]);
    if (my !== simSeq) return;
    sup = decodeSim(a); free = decodeSim(b);
    tl.setData(sup, free, ens); queueFrame(); renderSimResults();
  } catch (e) { toast(`<b>Simulation impossible</b><br>${String((e as Error)?.message ?? e)}`); }
  finally { setBusy(-1); }
}
async function runEns() {
  setBusy(1, "ensemble"); const btn = document.getElementById("b-ens") as HTMLButtonElement | null; if (btn) btn.disabled = true;
  try {
    const r = await api.ensemble(buildReq(false));
    ens = decodeEns(r); layerOn.prob = true; map.setVisible("prob", true);
    tl.setData(sup, free, ens); queueFrame(); renderSimResults();
  } catch (e) { toast(`<b>Ensemble impossible</b><br>${String((e as Error)?.message ?? e)}`); }
  finally { setBusy(-1); if (btn) btn.disabled = false; }
}
async function runForecast(p?: ToMapPayload) {
  setBusy(1, "prévision");
  try {
    const r = await api.forecast({ sim: buildReq(false), t_min: p ? p.seed.t_min : t, obs: p?.seed });
    const idx = Math.min(fc?.idx ?? 1, r.layers_b64.length - 1);
    fc = { resp: r, layers: r.layers_b64.map(b64ToBytes), idx, label: p ? p.label : `état simulé à ${fmtFull(r.t0_min)}` };
    layerOn.prob = true; map.setVisible("prob", true);
    if (p) {
      const rays: GeoJSON.Feature[] = [];
      const fov: [number, number][] = [[p.cam.lon, p.cam.lat]];
      for (let a = -p.cam.fov / 2; a <= p.cam.fov / 2; a += p.cam.fov / 12) fov.push(destinationPt(p.cam.lon, p.cam.lat, p.cam.az + a, 12));
      fov.push([p.cam.lon, p.cam.lat]);
      rays.push({ type: "Feature", geometry: { type: "Polygon", coordinates: [fov] }, properties: { k: "fov" } }, { type: "Feature", geometry: { type: "Point", coordinates: [p.cam.lon, p.cam.lat] }, properties: { k: "cam" } });
      for (const ry of p.rays) rays.push({ type: "Feature", geometry: { type: "LineString", coordinates: [[p.cam.lon, p.cam.lat], destinationPt(p.cam.lon, p.cam.lat, ry.az, 25)] }, properties: { k: "ray", c: ry.cls === "fire" ? "#ff6a3d" : "#9fb4c7" } });
      map.setRays({ type: "FeatureCollection", features: rays });
      setTime(p.seed.t_min);
      map.flyTo(p.cam.lon, p.cam.lat, 10.4);
      if (!r.inside_domain) toast("<b>Hors de la zone d'étude</b><br>Le milieu du rayon sort du domaine : la prévision est vide.");
    }
    renderForecast(); queueFrame();
  } catch (e) { toast(`<b>Prévision impossible</b><br>${String((e as Error)?.message ?? e)}`); }
  finally { setBusy(-1); }
}
function clearForecast() { fc = null; map?.setRays({ type: "FeatureCollection", features: [] }); map?.paintProbBytes(0, 0, null); queueFrame(); renderForecast(); }
const destinationPt = (lon: number, lat: number, brg: number, km: number): [number, number] => {
  const b = (brg * Math.PI) / 180; return [lon + (km * 1000 * Math.sin(b)) / (111320 * Math.cos((lat * Math.PI) / 180)), lat + (km * 1000 * Math.cos(b)) / 111320];
};
function renderForecast() {
  const box = document.getElementById("fc-res"); if (!box) return;
  if (!fc) { box.innerHTML = ""; return; }
  const r = fc.resp;
  box.innerHTML = `<p class="note"><b>Point de départ :</b> ${fc.label}${r.source === "sim" ? ` (${n0(r.observed_ha)} ha déjà brûlés)` : " ; direction seulement, distance tirée au hasard le long du rayon"} · ${r.n} membres · ${n0(r.elapsed_ms)} ms</p>
    <table><tr><th>Horizon</th><th class="num">Surface nouvelle, médiane (p10-p90)</th></tr>${r.horizons_h.map((h, i) => `<tr class="${i === fc!.idx ? "sel" : ""}"><td>+${h} h <span style="color:var(--dim)">${fmtHour(r.layer_min[i])}</span></td><td class="num"><b>${n0(r.new_area_q[i][1])}</b> ha <span style="color:var(--muted)">(${n0(r.new_area_q[i][0])}-${n0(r.new_area_q[i][2])})</span></td></tr>`).join("")}</table>
    ${r.communes.length ? `<table style="margin-top:6px"><tr><th>Commune</th><th class="num">P(touchée)</th></tr>${r.communes.slice(0, 5).map((c) => `<tr><td>${c.name}${c.evacuated ? ` <span class="badge ember">évacuée</span>` : ""}</td><td class="num">${n0(c.p_touch * 100)} %</td></tr>`).join("")}</table>` : ""}`;
}

async function showDataCards() {
  const m = $("#modal"); m.hidden = false;
  m.innerHTML = `<div class="box"><span class="spin"></span>Chargement des fiches</div>`;
  let cards = mounted ? init.data_cards : [];
  if (!cards.length && homeInit) { try { cards = (await homeInit).data_cards; } catch { /* hors ligne */ } }
  const extra = [
    { name: "EFFIS, surfaces brûlées", provider: "Commission européenne, JRC / Copernicus EMS", license: "réutilisation libre avec citation (Copernicus)", time_coverage: "2000 à aujourd'hui", acquisition: "mise à jour quotidienne", crs: "WGS 84", resolution: "MODIS 250 m, VIIRS 375 m, Sentinel-2 20 m", variables: "contour, date de détection, surface, occupation du sol", limitations: "feux de moins de 30 ha souvent absents ; date = première détection", url: "https://forest-fire.emergency.copernicus.eu/" },
    { name: "Points chauds VIIRS", provider: "NASA FIRMS, via GIBS", license: "données NASA ouvertes", time_coverage: "2012 (S-NPP) à aujourd'hui", acquisition: "2 passages par jour et par satellite (NOAA-20, NOAA-21)", crs: "WGS 84, tuiles Web Mercator", resolution: "375 m", variables: "anomalie thermique (affichage seul)", limitations: "nuages, fumée dense ; sources non végétales (industrie)", url: "https://www.earthdata.nasa.gov/data/tools/gibs" },
    { name: "Image VIIRS couleurs vraies", provider: "NASA GIBS", license: "données NASA ouvertes", time_coverage: "2018 à aujourd'hui (NOAA-20)", acquisition: "quotidienne, vers 13 h 30 locale", crs: "Web Mercator", resolution: "375 m (zoom 9)", variables: "réflectance corrigée, rouge, vert, bleu", limitations: "contexte visuel (fumées, nuages), non utilisé par les modèles", url: "https://www.earthdata.nasa.gov/data/tools/gibs" },
    { name: "IGN LiDAR HD", provider: "IGN", license: "Licence Ouverte 2.0", time_coverage: "programme 2021-2026 ; dalle de Noisy-sur-École acquise le 07/03/2024", acquisition: "avion, Leica TerrainMapper, nuage classé par l'IGN", crs: "Lambert-93 (EPSG:2154), altitudes IGN69", resolution: "≈ 10 points/m², dalles de 1 km², agrégé à 20 m", variables: "hauteur de canopée, couvert > 2 m, sous-bois 0,5-2 m, arbres (Sylva)", limitations: "acquisition hivernale (feuillus sans feuilles) ; 2 ans avant le feu", url: "https://geoservices.ign.fr/lidarhd" },
    { name: "Pyronear samples-francia", provider: "Pyronear (wildfires2025)", license: "Apache 2.0", time_coverage: "caméras de vigie françaises, 2023-2025", acquisition: "images fixes", crs: "image", resolution: "1280 px environ", variables: "boîtes YOLO de fumée", limitations: "fumée seulement, pas de flammes", url: "https://huggingface.co/datasets/pyronear/wildfires2025" },
    { name: "Segmentation de scène ADE20K (forêt)", provider: "OpenMMLab, UperNet ConvNeXt-S (Hugging Face)", license: "MIT (modèle) ; ADE20K, MIT CSAIL", time_coverage: "modèle publié en 2022", acquisition: "chaque image analysée", crs: "image", resolution: "512 px côté court", variables: "arbres, herbe, plantes, cultures : part de l'image", limitations: "versant boisé lointain classé « mountain »", url: "https://huggingface.co/openmmlab/upernet-convnext-small" },
    { name: "Détecteur Pyronear YOLO11s", provider: "Pyronear (rapid-raccoon v8.1.0)", license: "AGPL-3.0", time_coverage: "entraîné en mai 2026 sur les vigies Pyronear", acquisition: "chaque image analysée", crs: "image", resolution: "1024 px", variables: "boîtes de fumée, confiance", limitations: "fumée seulement ; a pu voir les images de test à l'entraînement", url: "https://huggingface.co/pyronear/yolo11s_rapid-raccoon_v8.1.0" },
    { name: "Météosat MTG-FCI", provider: "EUMETSAT, satellite MTG-I1 (imageur FCI), via EUMETView", license: "données EUMETSAT, réutilisation libre avec citation", time_coverage: "« température du feu » depuis le 5 août 2025, couleurs vraies depuis le 23 septembre 2024", acquisition: "une image toutes les 10 min (Europe et Afrique)", crs: "géostationnaire 0°, servi en Web Mercator et WGS 84", resolution: "1 à 2 km selon le canal", variables: "composition 3,8 µm (température de brillance), 2,2 et 1,6 µm (réflectance)", limitations: "image composée (pas de valeur physique directe) ; nuages ; petits feux sous le pixel ; signal du sol nu chauffé le jour", url: "https://view.eumetsat.int/" },
    { name: "FLAME 2 (RGB et thermique)", provider: "Northern Arizona University (Hopkins et al., IEEE Access 2022), copie Hugging Face", license: "CC BY 4.0", time_coverage: "brûlage dirigé de novembre 2021, Arizona ; paires 1-2 avant allumage, 3-7 pendant", acquisition: "drone DJI Mavic 2 Enterprise Advanced, 30 images/s, réduit à 5", crs: "image (vue aérienne, non géoréférencée)", resolution: "RGB 1920×1080 ou 3840×2160 ; thermique 640×512", variables: "vidéo RGB et vidéo thermique synchronisées ; étiquettes feu et fumée par intervalle d'images", limitations: "thermique en fausses couleurs à échelle automatique (pas de température) ; brûlage dirigé, pas un incendie ; deux palettes selon les paires", url: "https://ieee-dataport.org/open-access/flame-2-fire-detection-and-modeling-aerial-multi-spectral-image-dataset" },
    { name: "VisiFire (analyse spectrale RGB)", provider: "Université Bilkent, B. U. Töreyin (extraits de démonstration)", license: "aucune licence indiquée : usage local de test, citer Töreyin et al. 2006", time_coverage: "2006-2009", acquisition: "caméras fixes, 10 à 15 images/s", crs: "image", resolution: "320×240 à 400×256", variables: "vidéos de feux et pièges sans feu (phares, circulation)", limitations: "peu de vidéos, basse résolution ; seuils fixés sur ces mêmes vidéos", url: "http://signal.ee.bilkent.edu.tr/VisiFire/" },
    { name: "HPWREN FIgLib (test vidéo)", provider: "UC San Diego, HPWREN", license: "usage recherche, crédit HPWREN demandé", time_coverage: "2016 à 2026, 528 séquences", acquisition: "1 image par minute, 40 min avant et après l'allumage", crs: "image (caméra fixe)", resolution: "1536 à 3072 px (réduites à 1280)", variables: "instant d'allumage (vérité temporelle)", limitations: "Californie ; pas de boîtes ; feux choisis car visibles", url: "https://www.hpwren.ucsd.edu/FIgLib/" },
  ];
  const all = [...cards, ...extra];
  m.innerHTML = `<div class="box"><button class="btn small x" id="modal-x">Fermer</button><h2>Fiches de données</h2>
    <p class="note">Fournisseur, licence, couverture, acquisition, système de coordonnées, résolution, variables et limites de chaque source.</p>
    <table><tr><th>Source</th><th>Fournisseur · licence</th><th>Couverture · acquisition</th><th>SCR · résolution</th><th>Variables</th><th>Limites connues</th></tr>${all.map((c) => `
      <tr><td>${c.url ? `<a href="#" data-url="${c.url}">${c.name}</a>` : c.name}</td><td>${c.provider}<br><span style="color:var(--muted)">${c.license}</span></td><td>${c.time_coverage}<br><span style="color:var(--muted)">${c.acquisition}</span></td><td>${c.crs}<br><span style="color:var(--muted)">${c.resolution}</span></td><td>${c.variables}</td><td>${c.limitations}</td></tr>`).join("")}</table></div>`;
  $("#modal-x").onclick = () => (m.hidden = true);
  m.onclick = (e) => { if (e.target === m) m.hidden = true; };
  m.querySelectorAll<HTMLAnchorElement>("a[data-url]").forEach((a) => (a.onclick = (e) => { e.preventDefault(); openLink(a.dataset.url!); }));
}

async function recalibrate() {
  setBusy(1, "recalage");
  try {
    const r = await api.calibrate({ ...buildReq(false), k: undefined, supp_factor: undefined, free: false });
    calib = { k: r.params.k, supp: r.params.supp_factor };
    ui.kMul = 1; ui.suppPct = Math.round(Math.sqrt(calib.supp) * 100);
    renderParams(); await runSims();
    toast(`<b>Recalage</b> : k = ${r.calibration.k.value.toFixed(3)} · efficacité de la lutte = ${n1(r.calibration.supp.value * 100)} % (${n0(r.elapsed_ms)} ms)`);
  } catch (e) { toast(`<b>Recalage impossible</b><br>${String((e as Error)?.message ?? e)}`); }
  finally { setBusy(-1); }
}

function renderSimResults() {
  const v = mode === "sup" ? sup : free;
  const info = document.getElementById("sim-info"); if (!info || !v) return;
  info.innerHTML = `${v.nx}×${v.ny} cellules, ${n0(v.resp.elapsed_ms)} ms${ens ? ` ; ensemble : ${n0(ens.resp.elapsed_ms)} ms` : ""}.${isCase() ? ` Calage : k = ${calib.k.toFixed(3)} (800 ha, feu libre), lutte = ${n1(calib.supp * 100)} % de la vitesse libre (1 200 ha).` : " Non calibré : k = 1 (FBP), sans lutte."}`;

  const area = (s: SimView | null, m: number) => (s ? at(s.resp.area_h, m) : 0);
  if (isCase() && init.references.length > 1) {
    const rows = init.references.map((r) => {
      const s = area(sup, r.t_min), f = area(free, r.t_min), delta = (s - r.area_ha) / r.area_ha;
      const cls = Math.abs(delta) < 0.1 ? "good" : Math.abs(delta) < 0.35 ? "mid" : "bad";
      const role = r.role === "validation" ? `<span class="badge violet">validation</span>` : `<span class="badge teal">calage</span>`;
      return `<tr><td>${r.label}<br>${role}</td><td class="num">${n0(r.area_ha)}</td><td class="num ${cls}"><b>${n0(s)}</b><br><span style="font-size:10.5px">${delta >= 0 ? "+" : ""}${n0(delta * 100)} %</span></td><td class="num" style="color:var(--muted)">${n0(f)}</td></tr>`;
    }).join("");
    $("#checks").innerHTML = `<table><tr><th>Observation</th><th class="num">Cible</th><th class="num">Lutte</th><th class="num">Libre</th></tr>${rows}</table>
      <p class="note">Surfaces en hectares. La validation porte sur le total des deux foyers : choisir « Deux foyers » pour la comparer.</p>`;
  }
  const cm = ens ? ens.resp.communes : null;
  const list = (cm ?? v.resp.communes.map((c) => ({ id: c.id, name: c.name, population: c.population, p_touch: 1, eta: [c.eta_min, c.eta_min, c.eta_min] as [number, number, number], evacuated: c.evacuated }))).slice(0, 8);
  $("#communes").innerHTML = list.length ? `<table><tr><th>Commune</th>${cm ? `<th class="num">P</th>` : ""}<th class="num">Arrivée</th></tr>${list.map((c) => `
    <tr class="click" data-c="${c.id}"><td>${c.name}${c.evacuated ? ` <span class="badge ember" title="citée comme évacuée par la presse">évacuée</span>` : ""}</td>
    ${cm ? `<td class="num">${n0(c.p_touch * 100)} %${c.p_touch > 0 ? `<div class="bartrack"><i style="width:${c.p_touch * 100}%"></i></div>` : ""}</td>` : ""}<td class="num">${fmtFull(c.eta[1]).replace(/^\S+\s/, "")}</td></tr>`).join("")}</table>
    <p class="note">${cm ? "P : part des membres où le feu atteint la commune ; arrivée médiane." : "Première cellule de la commune atteinte par le feu simulé."}</p>` : `<p class="note">Aucune commune atteinte.</p>`;
  $("#communes").querySelectorAll<HTMLElement>("tr[data-c]").forEach((r) => (r.onclick = () => { const c = map.centroids.get(Number(r.dataset.c)); if (c) map.flyTo(c[0], c[1], 11.2); }));
}
