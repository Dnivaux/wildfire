import "./style.css";
import * as api from "./api";
import { Timeline } from "./charts";
import { MapView, type Basemap, type LayerKey } from "./mapview";
import { bus, type ToMapPayload } from "./bus";
import { initVideoView } from "./video";
import { initFranceView } from "./france";
import type { EnsView, FireEvent, ForecastResponse, Init, SimRequest, SimView, SpectralPayload } from "./types";
import {
  $, CLASS_COLORS, NEVER, at, b64ToBytes, b64ToU16, bearing, classOf, clamp, compass, debounce, dateOf, distKm, el, fmtDay, fmtFull, fmtHour,
  n0, n1, setOrigin, windAt, localToUtcHour,
} from "./util";

type Tab = "layers" | "events" | "sim" | "cams";
interface Ui { kMul: number; windBias: number; windScale: number; lbMax: number; suppPct: number; fix: string; igOffset: number; cell: number; ensN: number }

let init: Init;
let map: MapView;
let tl: Timeline;
let t = 0;                                     // minutes depuis l'origine de la zone
let playing = false;
let speed = 3;                                 // heures simulées par seconde
let mode: "sup" | "free" = "sup";
let scenario: "main" | "both" = "main";
let sup: SimView | null = null, free: SimView | null = null, ens: EnsView | null = null;
let tab: Tab = "sim";
let selectedFire = "";
let basemap: Basemap = "dark";
let calib = { k: 1, supp: 0.03 };
let busy = 0;
let exposed: number[] = [];
let frameQueued = false;
let spec: { p: SpectralPayload; bytes: Record<string, Uint8Array> } | null = null;
let specMode = "none";
let specThr = 0.27;
let specErr = "";
let fc: { resp: ForecastResponse; layers: Uint8Array[]; idx: number; label: string } | null = null;   // prévision 1 / 3 / 6 h affichée
const layerOn: Record<LayerKey, boolean> = { relief: true, fuel: false, communes: true, roads: true, cameras: true, events: true, smoke: true, sim: true, prob: false };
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
const dayKey = (m: number) => new Intl.DateTimeFormat("sv-SE", { timeZone: "Europe/Paris" }).format(dateOf(m));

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
  const bar = $("#splash-bar"), msg = $("#splash-msg"), err = $("#splash-err");
  try {
    const first = await api.init((pct, m) => { bar.style.width = `${pct}%`; msg.textContent = m; });
    msg.textContent = "Préparation de la carte…";
    bus.setServerChip = (ok, text) => { const c = $("#srv-chip"); (c.firstElementChild as HTMLElement).style.background = ok === null ? "var(--dim)" : ok ? "var(--teal)" : "var(--ember2)"; c.lastElementChild!.textContent = text; };
    bus.toMap = (p) => { switchView("map"); void runForecast(p); };
    buildTopbar(first);
    initVideoView($("#view-video"), { init: first, getT: () => t });
    initFranceView($("#view-france"), { simulateHere: (lon, lat, tLocal) => void goRegion(lon, lat, tLocal), toast, openLink });
    bindKeys();
    await mountRegion(first);
    switchView("map");
    $("#splash").classList.add("hide");
    setTimeout(() => $("#splash").remove(), 700);
  } catch (e) {
    err.hidden = false; err.textContent = String((e as Error)?.message ?? e);
    msg.textContent = "Échec du chargement";
  }
}

/** (Re)construit tout l'espace « Carte · Propagation » pour une zone : cas d'étude ou zone libre. */
async function mountRegion(newInit: Init) {
  if (playing) togglePlay(false);
  map?.destroy();
  fc = null; sup = null; free = null; ens = null; spec = null; specMode = "none"; specErr = ""; exposed = []; mode = "sup"; scenario = "main"; tab = "sim"; busy = 0;
  init = newInit; setOrigin(init);
  calib = { k: init.default_params.k, supp: init.default_params.supp_factor };
  Object.assign(ui, { kMul: 1, windBias: 0, windScale: 1, lbMax: 5, suppPct: Math.round(Math.sqrt(calib.supp) * 100), fix: "15-00", igOffset: 0, cell: 100, ensN: 200 });
  Object.assign(layerOn, { relief: true, fuel: false, communes: true, roads: true, cameras: true, events: true, smoke: true, sim: true, prob: false });
  selectedFire = mainEvent().id;
  t = clamp(mainEvent().t_min + (isCase() ? 210 : 180), 0, init.hours * 60 - 1);
  buildRegionPanels(); refreshTopbar();
  map = new MapView("map", init);
  map.onEvent = (ev) => selectEvent(ev);
  map.onCommune = (name, id, pop, ll) => {
    const sv = sup?.resp.communes.find((c) => c.id === id), ev = ens?.resp.communes.find((c) => c.id === id);
    const eta = ev ? `arrivée médiane ${fmtFull(ev.eta[1])} (P = ${n0(ev.p_touch * 100)} %)` : sv ? `atteinte vers ${fmtFull(sv.eta_min)}` : "non atteinte dans la simulation";
    void ll;
    toast(`<b>${name}</b> · ${n0(pop)} hab.<br>${eta}`);
  };
  tl = new Timeline($("#chart") as HTMLCanvasElement, init, $("#tip"));
  tl.onTime = (m) => setTime(m);
  await map.ready;
  map.setBasemap(basemap);
  renderTab();
  setTime(t);
  await runSims();
  if (isCase()) void loadSpectral(specThr); else paintSpectralMode();
  void runEns();
}

/** Zone libre : charge la zone autour d'un point (heure locale de Paris, vide = maintenant) puis affiche la carte. */
async function goRegion(lon: number, lat: number, tLocal: string) {
  showLoading("Préparation de la zone", "Données IGN, relief et météo…");
  try {
    const tUtc = tLocal ? localToUtcHour(tLocal) : "";
    const r = await api.regionInit(lon, lat, tUtc, (pct, m) => setLoading(pct, m));
    await mountRegion(r);
    switchView("map");
  } catch (e) { toast(`<b>Zone impossible</b><br>${String((e as Error)?.message ?? e)}`); }
  finally { hideLoading(); }
}
async function goHome() {
  if (init?.region.kind === "case") { switchView("map"); setTime(mainEvent().t_min + 210); return; }
  showLoading("Retour à Fontainebleau", "Lecture du cache…");
  try { const r = await api.init((pct, m) => setLoading(pct, m)); await mountRegion(r); switchView("map"); }
  catch (e) { toast(`<b>Chargement impossible</b><br>${String((e as Error)?.message ?? e)}`); }
  finally { hideLoading(); }
}

function showLoading(title: string, msg: string) {
  const m = $("#modal"); m.hidden = false;
  m.innerHTML = `<div class="box" style="width:min(520px,92vw)"><h2>${title}</h2><div class="progress"><i id="ld-bar"></i></div><p class="note" id="ld-msg">${msg}</p></div>`;
  m.onclick = null;
}
function setLoading(pct: number, msg: string) {
  const b = document.getElementById("ld-bar"), t2 = document.getElementById("ld-msg");
  if (b && pct >= 0) b.style.width = `${pct}%`; if (t2) t2.textContent = msg;
}
function hideLoading() { $("#modal").hidden = true; $("#modal").innerHTML = ""; }

// ---------------------------------------------------------------- structure de l'interface
function buildTopbar(first: Init) {
  $("#topbar").innerHTML = `
    <div class="brand"><div class="logo"></div><div><b>FireWatch</b><span>Danger, détection, propagation</span></div></div>
    <nav class="nav" id="nav"><button data-view="france">France · Danger</button><button data-view="map" class="on">Carte · Propagation</button><button data-view="video">Vidéo · Détection</button></nav>
    <button class="btn" id="btn-home" title="Aller directement au cas d'étude">🔥 Fontainebleau</button>
    <span class="chip" id="region-badge" title="Zone de la carte"><i class="dot"></i><span></span></span>
    <div id="map-controls" style="display:flex;align-items:center;gap:14px">
    <div class="clock"><div class="t" id="clock-t">--:--</div><div class="d" id="clock-d">--</div></div>
    <div class="controls">
      <button class="btn round" id="play" title="Lecture / pause (espace)">▶</button>
      <select id="speed" title="Vitesse de lecture"><option value="1">1 h / s</option><option value="3" selected>3 h / s</option><option value="6">6 h / s</option><option value="12">12 h / s</option></select>
      <button class="btn small" id="m6" title="−6 h (⇧←)">−6 h</button><button class="btn small" id="p6" title="+6 h (⇧→)">+6 h</button>
      <select id="goto" title="Aller à un moment clé"><option value="">Aller à…</option></select>
    </div></div>
    <div class="spacer"></div>
    <span class="chip" id="srv-chip" title="Serveur d'inférence (SAM 3.1)"><i class="dot" style="background:var(--dim)"></i><span>serveur : non testé</span></span>
    <span class="chip" id="busy"><i class="dot"></i><span>prêt</span></span>`;
  void first;
  $("#play").onclick = () => togglePlay();
  ($("#speed") as HTMLSelectElement).onchange = (e) => (speed = Number((e.target as HTMLSelectElement).value));
  $("#m6").onclick = () => setTime(t - 360); $("#p6").onclick = () => setTime(t + 360);
  ($("#goto") as HTMLSelectElement).onchange = (e) => { const v = (e.target as HTMLSelectElement).value; if (v) selectEvent(eventById(v)); (e.target as HTMLSelectElement).value = ""; };
  $("#nav").querySelectorAll<HTMLButtonElement>("button").forEach((b) => (b.onclick = () => switchView(b.dataset.view as "france" | "map" | "video")));
  $("#btn-home").onclick = () => void goHome();
}

function refreshTopbar() {
  const b = $("#region-badge"), c = isCase();
  (b.firstElementChild as HTMLElement).style.background = c ? "var(--teal)" : "var(--amber)";
  b.lastElementChild!.textContent = c ? "Fontainebleau · cas d'étude calibré" : `${init.region.name} · NON calibrée`;
  b.title = c ? "Simulation calée sur les observations de presse et validée par Sentinel-2" : "Zone libre : coefficients FBP par défaut, aucune observation de calage. Les surfaces sont des ordres de grandeur.";
  ($("#goto") as HTMLSelectElement).innerHTML = `<option value="">Aller à…</option>${init.events.filter((e) => e.kind !== "earlier").map((e) => `<option value="${e.id}">${fmtFull(e.t_min)} · ${e.label.split(":")[0]}</option>`).join("")}`;
}

function buildRegionPanels() {
  $("#bottom").innerHTML = `<canvas id="chart"></canvas>`;
  $("#right").innerHTML = `
    <div class="sit-time"><div class="small" id="s-day">--</div><div class="big" id="s-time">--</div></div>
    <div class="pane" style="padding-top:4px">
      <div class="kpis">
        <div class="kpi"><div class="l">Température</div><div class="v" id="k-t">--</div><div class="s" id="k-t2"></div></div>
        <div class="kpi"><div class="l">Humidité</div><div class="v" id="k-rh">--</div><div class="s" id="k-rh2"></div></div>
        <div class="kpi"><svg class="dial" viewBox="-22 -22 44 44"><circle r="19" fill="none" stroke="rgba(255,255,255,.15)"/><g id="dial"><path d="M0-15 L6 9 L0 5 L-6 9Z" fill="#ffb340"/></g></svg><div class="l">Vent</div><div class="v" id="k-w">--</div><div class="s" id="k-w2"></div></div>
        <div class="kpi"><div class="l">Pluie</div><div class="v" id="k-p">--</div><div class="s" id="k-p2"></div></div>
      </div>
      <h3 style="padding:0 14px">Danger incendie (FWI)</h3>
      <div class="gauge"><div class="cls" id="g-cls"><i></i><span></span></div> <span id="g-val" style="float:right;font-size:20px;font-weight:650"></span>
        <div class="scale" id="g-scale"></div><div class="ticks"><span>0</span><span>5</span><span>11</span><span>21</span><span>38</span><span>50</span><span>70+</span></div></div>
      <div class="kpis" style="padding-top:8px">
        <div class="kpi"><div class="l">FFMC · ISI</div><div class="v" id="k-ffmc" style="font-size:16px">--</div><div class="s">humidité du combustible fin · propagation</div></div>
        <div class="kpi"><div class="l">BUI · Angström</div><div class="v" id="k-bui" style="font-size:16px">--</div><div class="s">réserve de combustible · indice d'enseignement</div></div>
      </div>
      <h3 style="padding:0 14px">Fumée et feu simulé</h3>
      <div class="section" id="s-sim"></div>
      <h3 style="padding:0 14px">FWI quotidien (midi, norme EFFIS)</h3>
      <div class="section"><canvas id="season" width="300" height="86" style="width:100%;height:86px"></canvas></div>
    </div>`;
  $("#left").innerHTML = `
    <div class="tabs" id="tabs">
      <button class="tab" data-tab="layers">Couches</button><button class="tab" data-tab="events">Foyers</button>
      <button class="tab" data-tab="sim">Simulation</button><button class="tab" data-tab="cams">Vigies</button>
    </div><div class="pane" id="pane"></div>`;
  const g = $("#g-scale"); [5.2, 6, 10.1, 16.7, 12, 20].forEach((w, i) => { const s = el("i"); s.style.flex = String(w); s.style.background = CLASS_COLORS[i]; g.appendChild(s); });
  const mk = el("div", "mark"); mk.id = "g-mark"; g.appendChild(mk);

  $("#tabs").querySelectorAll<HTMLButtonElement>(".tab").forEach((b) => (b.onclick = () => { tab = b.dataset.tab as Tab; renderTab(); }));
}

function switchView(v: "france" | "map" | "video") {
  ($("#view-france") as HTMLElement).hidden = v !== "france"; ($("#view-map") as HTMLElement).hidden = v !== "map"; ($("#view-video") as HTMLElement).hidden = v !== "video";
  ($("#map-controls") as HTMLElement).style.display = v === "map" ? "flex" : "none";
  $("#nav").querySelectorAll<HTMLButtonElement>("button").forEach((b) => b.classList.toggle("on", b.dataset.view === v));
  if (v === "map") { map?.resize(); queueFrame(); } else if (playing) togglePlay(false);
  window.dispatchEvent(new CustomEvent("fw:view", { detail: v }));
}

function setBusy(delta: number) {
  busy += delta; const c = $("#busy"); c.classList.toggle("warn", busy > 0);
  c.lastElementChild!.innerHTML = busy > 0 ? `<span class="spin"></span>calcul…` : "prêt";
}
function toast(html: string) {
  const n = el("div", "tip", html); n.style.cssText = "position:fixed;left:50%;top:84px;transform:translateX(-50%);pointer-events:auto;z-index:50;max-width:420px";
  document.body.appendChild(n); setTimeout(() => n.remove(), 5000);
}
function openLink(url: string) {
  if (api.isDesktop) import("@tauri-apps/plugin-opener").then((m) => m.openUrl(url)); else window.open(url, "_blank");
}

// ---------------------------------------------------------------- temps et lecture
function setTime(v: number) { t = clamp(v, 0, init.hours * 60 - 1); tl?.setTime(t); queueFrame(); }
function queueFrame() { if (!frameQueued) { frameQueued = true; requestAnimationFrame(() => { frameQueued = false; frame(); }); } }
let last = 0;
function loop(ts: number) {
  if (!playing) return;
  const dt = Math.min(0.1, (ts - last) / 1000); last = ts;
  const nt = t + dt * speed * 60;
  if (nt >= init.hours * 60 - 1) { setTime(init.hours * 60 - 1); togglePlay(false); return; }
  setTime(nt); requestAnimationFrame(loop);
}
function togglePlay(on = !playing) {
  playing = on; $("#play").textContent = on ? "❚❚" : "▶";
  if (on) { if (t >= init.hours * 60 - 2) setTime(0); last = performance.now(); requestAnimationFrame(loop); }
}
function bindKeys() {
  window.addEventListener("keydown", (e) => {
    if ((e.target as HTMLElement).tagName === "INPUT" || (e.target as HTMLElement).tagName === "SELECT") return;
    if (e.code === "Space") { e.preventDefault(); togglePlay(); }
    else if (e.code === "ArrowRight") setTime(t + (e.shiftKey ? 360 : 60));
    else if (e.code === "ArrowLeft") setTime(t - (e.shiftKey ? 360 : 60));
  });
}
function selectEvent(ev: FireEvent) {
  selectedFire = ev.lon != null ? ev.id : selectedFire;
  setTime(ev.t_min + (ev.kind === "info" ? 0 : 30));
  if (ev.lon != null && ev.lat != null) map.flyTo(ev.lon, ev.lat, 11.3);
  if (tab === "events" || tab === "cams") renderTab();
}

// ---------------------------------------------------------------- image : tout ce qui dépend de t
function frame() {
  const view = mode === "sup" ? sup : free;
  map.paintSim(view, t);
  if (layerOn.prob) { if (fc) map.paintProbBytes(fc.resp.nx, fc.resp.ny, fc.layers[fc.idx]); else map.paintProb(ens, t); }
  map.setEventsTime(t, fixMin());
  const w = init.weather, [ws, wd] = windAt(w.wind_ms, w.wind_dir, t);
  const cones = init.events.filter((e) => e.lon != null && ["main", "secondary", "resume"].includes(e.kind) && t >= e.t_min && t < fixMin())
    .map((e) => ({ lon: e.lon!, lat: e.lat!, windFrom: wd, speed: ws }));
  map.setSmoke(cones);
  updateExposure();
  $("#clock-t").textContent = fmtHour(t); $("#clock-d").textContent = fmtDay(t);
  renderSituation(ws, wd);
  if (tab === "events") updateEventCards();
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
  $("#s-day").textContent = fmtDay(t); $("#s-time").textContent = fmtHour(t);
  $("#k-t").innerHTML = `${n1(T)}<small> °C</small>`; $("#k-t2").textContent = `jour max ${n1(Math.max(...w.temp.slice(Math.floor(t / 1440) * 24, Math.floor(t / 1440) * 24 + 24)))} °C`;
  $("#k-rh").innerHTML = `${n0(RH)}<small> %</small>`; $("#k-rh2").textContent = RH < 25 ? "très sec" : RH < 40 ? "sec" : "modéré";
  $("#k-w").innerHTML = `${n1(ws)}<small> m/s</small>`; $("#k-w2").textContent = `d'${compass(wd)} (${n0(wd)}°) · rafales non résolues`;
  $("#dial").setAttribute("transform", `rotate(${(wd + 180) % 360})`);
  const h = Math.min(init.hours - 1, Math.floor(t / 60));
  $("#k-p").innerHTML = `${n1(w.precip[h])}<small> mm/h</small>`; $("#k-p2").textContent = w.precip.slice(Math.max(0, h - 23), h + 1).reduce((a, b) => a + b, 0) < 0.5 ? "aucune pluie sur 24 h" : `${n1(w.precip.slice(Math.max(0, h - 23), h + 1).reduce((a, b) => a + b, 0))} mm sur 24 h`;
  $("#g-cls").style.color = col; ($("#g-cls i") as HTMLElement).style.background = col; $("#g-cls span").textContent = init.class_names[cls];
  $("#g-val").textContent = n1(fwi);
  $("#g-mark").style.left = `calc(${clamp(fwi / 70, 0, 1) * 100}% - 1px)`;
  $("#k-ffmc").textContent = `${n1(at(w.ffmc, t))} · ${n1(at(w.isi, t))}`;
  $("#k-bui").textContent = `${n0(at(w.bui, t))} · ${n1(at(w.angstrom, t))}`;

  const smokeTo = (wd + 180) % 360, active = init.events.some((e) => e.lon != null && ["main", "secondary", "resume"].includes(e.kind) && t >= e.t_min && t < fixMin());
  const sa = sup ? at(sup.resp.area_h, t) : 0, fa = free ? at(free.resp.area_h, t) : 0, reached = sup?.resp.communes.filter((c) => c.eta_min <= t) ?? [];
  const nearest = init.references.map((r) => ({ r, d: Math.abs(r.t_min - t) })).sort((a, b) => a.d - b.d)[0];
  $("#s-sim").innerHTML = `
    <div style="margin-bottom:8px">${active ? `Fumée vers <b>${compass(smokeTo)}</b> (${n0(smokeTo)}°), couloir de 3 h de transport` : `<span style="color:var(--muted)">aucun foyer actif à cet instant</span>`}</div>
    <table><tr><td>Surface brûlée simulée (avec lutte)</td><td class="num"><b>${n0(sa)}</b> ha</td></tr>
    <tr><td>Feu libre (sans lutte)</td><td class="num">${n0(fa)} ha</td></tr>
    <tr><td>Communes atteintes</td><td class="num">${reached.length}${reached.length ? ` <span style="color:var(--muted)">(${reached.slice(0, 2).map((c) => c.name).join(", ")}${reached.length > 2 ? "…" : ""})</span>` : ""}</td></tr>
    ${nearest.d <= 360 ? `<tr><td>Observation proche</td><td class="num"><span class="badge teal">${n0(nearest.r.area_ha)} ha · ${fmtHour(nearest.r.t_min)}</span></td></tr>` : ""}</table>`;
  drawSeason();
}

function drawSeason() {
  const cv = $("#season") as HTMLCanvasElement, c = cv.getContext("2d")!, dpr = window.devicePixelRatio || 1;
  const r = cv.getBoundingClientRect(); if (cv.width !== Math.round(r.width * dpr)) { cv.width = Math.round(r.width * dpr); cv.height = Math.round(86 * dpr); }
  c.setTransform(dpr, 0, 0, dpr, 0, 0); c.clearRect(0, 0, r.width, 86);
  const rows = init.daily, endKey = dayKey(init.hours * 60 - 1), after = rows.findIndex((d) => d.date > endKey), end = after < 0 ? rows.length - 1 : Math.max(0, after - 1);
  const days = rows.slice(Math.max(0, end - 59), end + 1), bw = (r.width - 4) / days.length, cur = dayKey(t);
  const maxv = 80;
  days.forEach((d, i) => {
    const h = Math.min(1, d.fwi / maxv) * 62, x = 2 + i * bw;
    c.fillStyle = CLASS_COLORS[d.class]; c.globalAlpha = d.date === cur ? 1 : 0.62; c.fillRect(x, 66 - h, bw - 1, h);
    if (d.date === cur) { c.globalAlpha = 1; c.fillStyle = "#fff"; c.fillRect(x - 1, 70, bw + 1, 2); }
  });
  c.globalAlpha = 1; c.fillStyle = "#5d6b7a"; c.font = "10px -apple-system, system-ui"; c.textAlign = "left"; c.fillText(days[0]?.date.slice(5).replace("-", "/") ?? "", 2, 82);
  c.textAlign = "right"; c.fillText(days[days.length - 1]?.date.slice(5).replace("-", "/") ?? "", r.width - 2, 82);
  c.textAlign = "center"; c.fillStyle = "#8796a6"; c.fillText("60 derniers jours", r.width / 2, 82);
}

// ---------------------------------------------------------------- panneau gauche
function renderTab() {
  $("#tabs").querySelectorAll<HTMLButtonElement>(".tab").forEach((b) => b.classList.toggle("on", b.dataset.tab === tab));
  const pane = $("#pane");
  if (tab === "layers") renderLayers(pane); else if (tab === "events") renderEvents(pane); else if (tab === "sim") renderSimTab(pane);
  else renderCams(pane);
}

function renderLayers(pane: HTMLElement) {
  const base = basemap;
  const tg = (key: LayerKey, label: string, sub = "") => `<label class="toggle"><input type="checkbox" data-layer="${key}" ${layerOn[key] ? "checked" : ""}><span class="sw"></span><span class="lab">${label}<br><span class="sub">${sub}</span></span></label>`;
  const present = new Set(b64ToBytes(init.fuel.b64));
  pane.innerHTML = `
    <h3>Fond de carte</h3>
    <div class="seg" id="bm"><button data-b="dark" class="${base === "dark" ? "on" : ""}">Sombre</button><button data-b="plan" class="${base === "plan" ? "on" : ""}">Plan IGN</button><button data-b="ortho" class="${base === "ortho" ? "on" : ""}">Photo aérienne</button></div>
    <h3>Données</h3>
    ${tg("relief", "Relief", "ombrage RGE ALTI (IGN)")}
    ${tg("fuel", "Combustibles", "BD Forêt V2 + BD CARTO")}
    <div class="legend">${init.fuel_names.map((n, i) => present.has(i) && i ? `<div><i style="background:rgb(${init.fuel_colors[i].join(",")})"></i>${n}</div>` : "").join("")}</div>
    ${tg("communes", "Communes", "BD CARTO, exposition en orange")}
    ${tg("roads", "Routes principales", "BD CARTO, A6 en blanc")}
    ${tg("cameras", "Caméras de surveillance", `${init.cameras.length} points OSM (data.gouv.fr)`)}
    ${isCase() ? `<h3>Spectral · Sentinel-2</h3>
    <select id="spec-mode" style="width:100%">${SPEC_MODES.map(([k, l]) => `<option value="${k}" ${k === specMode ? "selected" : ""}>${l}</option>`).join("")}</select>
    <div class="row" style="margin-top:8px"><label>Seuil dNBR « brûlé »</label><select id="spec-thr" style="grid-column:2/4">${[0.15, 0.2, 0.27, 0.35].map((v) => `<option value="${v}" ${v === specThr ? "selected" : ""}>${v}</option>`).join("")}</select></div>
    <p class="note" id="spec-note"></p>` : ""}
    <h3>Analyse</h3>
    ${tg("events", "Foyers", "chronologie de la presse")}
    ${tg("smoke", "Couloir de fumée", "vent ERA5 de l'heure")}
    ${tg("sim", "Propagation simulée", "front vif → braises")}
    ${tg("prob", "Probabilité de brûlure", "ensemble Monte-Carlo")}
    <h3>Sources</h3>
    <button class="btn small" id="b-cards">Fiches de données (licences, résolutions, limites)</button>
    <ul class="src">${init.sources.map(([l, u]) => `<li><a href="#" data-url="${u}">${l}</a></li>`).join("")}</ul>
    <p class="note">Les heures sont en heure d'été (UTC+2). Positions des foyers approchées. Données ouvertes, aucune clé d'API.</p>`;
  pane.querySelectorAll<HTMLInputElement>("input[data-layer]").forEach((i) => (i.onchange = () => { const k = i.dataset.layer as LayerKey; layerOn[k] = i.checked; map.setVisible(k, i.checked); if (k === "prob") queueFrame(); }));
  pane.querySelectorAll<HTMLButtonElement>("#bm button").forEach((b) => (b.onclick = () => { basemap = b.dataset.b as Basemap; map.setBasemap(basemap); pane.querySelectorAll("#bm button").forEach((x) => x.classList.toggle("on", x === b)); }));
  pane.querySelectorAll<HTMLAnchorElement>("a[data-url]").forEach((a) => (a.onclick = (e) => { e.preventDefault(); openLink(a.dataset.url!); }));
  $("#b-cards").onclick = () => showDataCards();
  if (isCase()) {
    ($("#spec-mode") as HTMLSelectElement).onchange = (e) => { specMode = (e.target as HTMLSelectElement).value; paintSpectralMode(); };
    ($("#spec-thr") as HTMLSelectElement).onchange = (e) => { specThr = Number((e.target as HTMLSelectElement).value); void loadSpectral(specThr); };
  }
  paintSpectralMode();
}

const SPEC_MODES: [string, string][] = [["none", "Aucun"], ["ndvi", "NDVI avant le feu (8/07)"], ["ndmi", "NDMI avant le feu (8/07)"], ["dnbr_mid", "dNBR 13/07 (feu en cours)"], ["dnbr_post", "dNBR 20/07"],
  ["burnt_post", "Cicatrice observée 20/07 (dNBR > seuil)"], ["agree_mid", "Accord simulation / cicatrice 13/07"], ["agree_post", "Accord simulation / cicatrice 20/07"]];
const SPEC_HELP: Record<string, string> = {
  ndvi: "Vert foncé = végétation dense ; beige = sol nu ou champ moissonné.", ndmi: "Rouge = sec ; bleu = humide (corrélé à l'humidité de la végétation, pas une mesure).",
  dnbr_mid: "Jaune à rouge = forte baisse du NBR. Attention : la fumée et les flammes faussent cette date.", dnbr_post: "Jaune à rouge = forte baisse du NBR entre le 8 et le 20 juillet.",
  burnt_post: "Rouge = dNBR au-dessus du seuil. Les champs moissonnés apparaissent aussi (la validation les exclut : forêt seulement).",
  agree_mid: "Vert : brûlé observé ET simulé ; orange : simulé seulement ; bleu : observé seulement (forêt, cellules valides).", agree_post: "Vert : brûlé observé ET simulé ; orange : simulé seulement ; bleu : observé seulement (forêt, cellules valides).",
};
const ramp = (v: number, stops: [number, number[]][]): number[] => {
  if (v <= stops[0][0]) return stops[0][1]; for (let i = 1; i < stops.length; i++) if (v <= stops[i][0]) { const [a, ca] = stops[i - 1], [b, cb] = stops[i], f = (v - a) / (b - a); return ca.map((c, k) => c * (1 - f) + cb[k] * f); } return stops[stops.length - 1][1];
};
function paintSpectralMode() {
  const note = document.getElementById("spec-note");
  if (!spec) { map.paintSpectral(init.domain.nx, init.domain.ny, null); if (note) note.innerHTML = specErr ? `<span class="mid">${specErr}</span>` : "chargement…"; return; }
  if (note) note.textContent = `${SPEC_HELP[specMode] ?? ""} Scènes : ${spec.p.meta.pre.scene.slice(0, 3)} 8/07 · ${spec.p.meta.mid.scene.slice(0, 3)} 13/07 · ${spec.p.meta.post.scene.slice(0, 3)} 20/07 (Copernicus).`;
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
  if (!spec) { box.innerHTML = `<p class="note">${specErr || "Chargement…"}<br>Données : <code>python python/sentinel2_fire.py</code> (images Sentinel-2 libres, sans clé).</p>`; return; }
  const v = spec.p.validation, row = (label: string, s: typeof v.mid, extra = "") => `<tr><td>${label}${extra}</td><td class="num">${n0(s.obs_ha)}</td><td class="num">${n0(s.sim_ha)}</td><td class="num">${s.precision.toFixed(2)} / ${s.recall.toFixed(2)}</td><td class="num">${s.iou.toFixed(2)}</td><td class="num"><b>${s.auc.toFixed(2)}</b></td></tr>`;
  box.innerHTML = `<table><tr><th>Date</th><th class="num">Obs. ha</th><th class="num">Sim. ha</th><th class="num">Préc. / rappel</th><th class="num">IoU</th><th class="num">AUC</th></tr>
    ${row("13/07 12:57", v.mid, `<br><span style="color:var(--dim);font-size:10px">fumée : peu fiable</span>`)}${row("20/07 (final)", v.post)}</table>
    <p class="note">Forêt seulement (les moissons faussent le dNBR), dNBR &gt; ${v.threshold}, ${v.n_members} membres, deux foyers avec lutte. <b>AUC</b> : la probabilité d'ensemble classe-t-elle les cellules brûlées avant les autres ? (0,5 = hasard). Les surfaces observées dépendent du seuil (600 à 1 450 ha le 20/07 selon le seuil), loin des ~2 000 ha de presse : un feu de sous-bois sous canopée change peu le NBR.</p>`;
}

function evActive(e: FireEvent) { return e.kind !== "earlier" && e.kind !== "info" ? t >= e.t_min && t < e.t_min + 24 * 60 : t >= e.t_min && t < e.t_min + 12 * 60; }
function renderEvents(pane: HTMLElement) {
  pane.innerHTML = `<h3>Chronologie rapportée</h3><p class="note">D'après la presse et la synthèse Wikipédia. Cliquer pour se placer sur l'événement.</p>` + init.events.map((e) => `
    <div class="card" data-ev="${e.id}"><div class="h"><span class="title">${e.label}</span><span class="badge ${e.kind === "main" ? "ember" : e.kind === "info" ? "violet" : ""}">${e.kind === "main" ? "principal" : e.kind === "secondary" ? "secondaire" : e.kind === "earlier" ? "avant" : e.kind === "resume" ? "reprise" : "bilan"}</span></div>
      <div class="time">${e.uncertain_time ? "≈ " : ""}${fmtFull(e.t_min)}${e.area_ha ? ` · ${n1(e.area_ha)} ha` : ""}${e.uncertain_time ? " · heure estimée" : ""}</div><div class="body">${e.note}</div></div>`).join("");
  pane.querySelectorAll<HTMLElement>(".card").forEach((c) => (c.onclick = () => selectEvent(eventById(c.dataset.ev!))));
  updateEventCards();
}
function updateEventCards() {
  document.querySelectorAll<HTMLElement>("#pane .card[data-ev]").forEach((c) => c.classList.toggle("active", evActive(eventById(c.dataset.ev!))));
}

// ---------------------------------------------------------------- onglet simulation
function renderSimTab(pane: HTMLElement) {
  const sl = (id: string, label: string, min: number, max: number, step: number, val: number) =>
    `<div class="row"><label for="${id}">${label}</label><input type="range" id="${id}" min="${min}" max="${max}" step="${step}" value="${val}"><output id="${id}-o"></output></div>`;
  pane.innerHTML = `
    <h3>Propagation du feu</h3>
    ${isCase() ? "" : `<p class="note" style="border-left:3px solid var(--amber);padding-left:8px"><b>Zone libre : simulation non calibrée.</b> Coefficients FBP par défaut, aucune lutte, aucun fait observé pour caler ou valider. Les surfaces sont des ordres de grandeur ; ne pas s'en servir comme prévision opérationnelle.</p>`}
    <p class="note">Temps de parcours minimal (Finney) sur grille de 100 m : ellipse FBP en tête, vent et humidité du combustible <b>horaires</b> (ERA5 → FFMC horaire), combustibles BD Forêt, pente RGE ALTI.</p>
    <div class="seg" id="mode"><button data-m="sup" class="${mode === "sup" ? "on" : ""}">Avec lutte</button><button data-m="free" class="${mode === "free" ? "on" : ""}">Feu libre</button></div>
    <div style="height:8px"></div>
    ${isCase() ? `<div class="seg" id="scen"><button data-s="main" class="${scenario === "main" ? "on" : ""}">Foyer principal</button><button data-s="both" class="${scenario === "both" ? "on" : ""}">Deux foyers</button></div>` : ""}
    <h3>Paramètres</h3>
    ${sl("p-k", isCase() ? "Vitesse (× calage)" : "Vitesse (× FBP)", 0.4, 2.5, 0.05, ui.kMul)}
    ${sl("p-bias", "Direction du vent", -40, 40, 1, ui.windBias)}
    ${sl("p-ws", "Vitesse du vent ×", 0.5, 1.6, 0.05, ui.windScale)}
    ${sl("p-lb", "Étroitesse max L/l", 2, 8, 0.5, ui.lbMax)}
    ${isCase() ? sl("p-supp", "Efficacité de la lutte", 0, 100, 1, ui.suppPct) : ""}
    ${sl("p-ig", "Heure d'allumage", -120, 120, 10, ui.igOffset)}
    ${isCase() ? `<div class="row"><label>Fixation</label><select id="p-fix" style="grid-column:2/4"><option value="14-12">14/07 12 h</option><option value="15-00">15/07 00 h</option><option value="15-12">15/07 12 h</option><option value="none">aucune</option></select></div>` : ""}
    <div class="row"><label>Résolution</label><select id="p-cell" style="grid-column:2/4"><option value="100">100 m (rapide)</option><option value="50">50 m (précis)</option></select></div>
    <div style="display:flex;gap:8px;margin-top:10px;flex-wrap:wrap">
      <button class="btn primary" id="b-ens">Ensemble <span id="ens-n">${ui.ensN}</span></button>
      ${isCase() ? `<button class="btn" id="b-cal">Recaler</button>` : ""}<button class="btn" id="b-reset">Réinitialiser</button>
    </div>
    <p class="note" id="sim-info"></p>
    <h3>Prévision à 1 / 3 / 6 h</h3>
    <p class="note">L'état au moment affiché (<b>observation</b> : feu simulé${isCase() ? " calé" : " non calibré"}) est figé ; seuls le vent, la vitesse et la lutte varient. La carte montre la <b>probabilité</b> qu'une cellule soit touchée, distincte de l'état observé.</p>
    <div class="seg" id="fc-h"><button data-i="0">+1 h</button><button data-i="1" class="on">+3 h</button><button data-i="2">+6 h</button></div>
    <div style="display:flex;gap:8px;margin-top:8px"><button class="btn primary" id="b-fc">Prévoir depuis l'instant affiché</button><button class="btn" id="b-fc-x">Effacer</button></div>
    <div id="fc-res"></div>
    ${isCase() ? `<h3>Contrôle sur les observations</h3><div id="checks"></div>` : ""}
    <h3>Communes atteintes</h3><div id="communes"></div>
    ${isCase() ? `<h3>Validation Sentinel-2 (cicatrice dNBR)</h3><div id="spec-val"></div>` : ""}`;
  if (isCase()) ($("#p-fix") as HTMLSelectElement).value = ui.fix;
  ($("#p-cell") as HTMLSelectElement).value = String(ui.cell);
  const bindRange = (id: string, key: keyof Ui, fmt: (v: number) => string) => {
    const i = $(`#${id}`) as HTMLInputElement, o = $(`#${id}-o`);
    const upd = () => { (ui[key] as number) = Number(i.value); o.textContent = fmt(Number(i.value)); };
    i.oninput = () => { upd(); rerun(); }; upd();
  };
  bindRange("p-k", "kMul", (v) => `×${v.toFixed(2)}`); bindRange("p-bias", "windBias", (v) => `${v > 0 ? "+" : ""}${v}°`); bindRange("p-ws", "windScale", (v) => `×${v.toFixed(2)}`);
  bindRange("p-lb", "lbMax", (v) => `${v}`); if (isCase()) bindRange("p-supp", "suppPct", (v) => `${n1((v / 100) ** 2 * 100)} %`);
  bindRange("p-ig", "igOffset", (v) => `${v > 0 ? "+" : ""}${v} min`);
  if (isCase()) ($("#p-fix") as HTMLSelectElement).onchange = (e) => { ui.fix = (e.target as HTMLSelectElement).value; rerun(); };
  ($("#p-cell") as HTMLSelectElement).onchange = (e) => { ui.cell = Number((e.target as HTMLSelectElement).value); rerun(); };
  pane.querySelectorAll<HTMLButtonElement>("#mode button").forEach((b) => (b.onclick = () => { mode = b.dataset.m as "sup" | "free"; pane.querySelectorAll("#mode button").forEach((x) => x.classList.toggle("on", x === b)); queueFrame(); renderSimResults(); }));
  pane.querySelectorAll<HTMLButtonElement>("#scen button").forEach((b) => (b.onclick = () => { scenario = b.dataset.s as "main" | "both"; pane.querySelectorAll("#scen button").forEach((x) => x.classList.toggle("on", x === b)); rerun(); }));
  $("#b-ens").onclick = () => void runEns();
  $("#b-fc").onclick = () => void runForecast();
  $("#b-fc-x").onclick = () => clearForecast();
  pane.querySelectorAll<HTMLButtonElement>("#fc-h button").forEach((b) => (b.onclick = () => { if (fc) fc.idx = Number(b.dataset.i); pane.querySelectorAll("#fc-h button").forEach((x) => x.classList.toggle("on", x === b)); queueFrame(); renderForecast(); }));
  if (isCase()) $("#b-cal").onclick = () => void recalibrate();
  $("#b-reset").onclick = () => { Object.assign(ui, { kMul: 1, windBias: 0, windScale: 1, lbMax: 5, suppPct: Math.round(Math.sqrt(calib.supp) * 100), fix: "15-00", igOffset: 0, cell: 100 }); renderTab(); rerun(); };
  renderSimResults();
  renderForecast();
  renderSpecVal();
}

const rerun = debounce(() => { ens = null; clearForecast(); tl.setData(sup, free, null); map.paintProb(null, t); void runSims(); }, 140);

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
let simSeq = 0;

async function runEns() {
  setBusy(1); const btn = document.getElementById("b-ens") as HTMLButtonElement | null; if (btn) btn.disabled = true;
  try {
    const r = await api.ensemble(buildReq(false));
    ens = decodeEns(r); layerOn.prob = true; map.setVisible("prob", true);
    tl.setData(sup, free, ens); queueFrame(); renderSimResults();
    if (tab === "layers") renderTab();
  } catch (e) { toast(`<b>Ensemble impossible</b><br>${String((e as Error)?.message ?? e)}`); }
  finally { setBusy(-1); if (btn) btn.disabled = false; }
}

async function runForecast(p?: ToMapPayload) {
  setBusy(1);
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
      if (!r.inside_domain) toast("<b>Hors de la zone d'étude</b><br>Le milieu du rayon sort du domaine (Fontainebleau) : la prévision est vide.");
    }
    tab = "sim"; renderTab(); queueFrame();
  } catch (e) { toast(`<b>Prévision impossible</b><br>${String((e as Error)?.message ?? e)}`); }
  finally { setBusy(-1); }
}
function clearForecast() { fc = null; map?.setRays({ type: "FeatureCollection", features: [] }); map?.paintProbBytes(0, 0, null); if (ens) layerOn.prob = true; queueFrame(); renderForecast(); }
const destinationPt = (lon: number, lat: number, brg: number, km: number): [number, number] => {
  const b = (brg * Math.PI) / 180; return [lon + (km * 1000 * Math.sin(b)) / (111320 * Math.cos((lat * Math.PI) / 180)), lat + (km * 1000 * Math.cos(b)) / 111320];
};
function renderForecast() {
  const box = document.getElementById("fc-res"); if (!box) return;
  if (!fc) { box.innerHTML = ""; return; }
  const r = fc.resp;
  box.innerHTML = `<p class="note"><b>Source :</b> ${fc.label}${r.source === "sim" ? ` (${n0(r.observed_ha)} ha déjà brûlés)` : " : <b>direction seulement</b>, la distance est tirée au hasard le long du rayon"} · ${r.n} membres · ${n0(r.elapsed_ms)} ms</p>
    <table><tr><th>Horizon</th><th class="num">Surface nouvelle (ha)</th></tr>${r.horizons_h.map((h, i) => `<tr class="${i === fc!.idx ? "sel" : ""}"><td>+${h} h <span style="color:var(--dim)">${fmtHour(r.layer_min[i])}</span></td><td class="num"><b>${n0(r.new_area_q[i][1])}</b> <span style="color:var(--muted)">(${n0(r.new_area_q[i][0])}-${n0(r.new_area_q[i][2])})</span></td></tr>`).join("")}</table>
    <table style="margin-top:6px"><tr><th>Commune</th><th class="num">P d'être touchée</th></tr>${r.communes.slice(0, 6).map((c) => `<tr><td>${c.name}${c.evacuated ? ` <span class="badge ember">évacuée</span>` : ""}</td><td class="num">${n0(c.p_touch * 100)} %</td></tr>`).join("") || `<tr><td colspan="2" class="note">Aucune commune concernée.</td></tr>`}</table>`;
}

function showDataCards() {
  const m = $("#modal"); m.hidden = false;
  m.innerHTML = `<div class="box"><button class="btn small x" id="modal-x">Fermer</button><h2>Fiches de données</h2>
    <p class="note">Fournisseur, licence, couverture, acquisition, système de coordonnées, résolution, variables et limites de chaque source (consigne : « Prepare the Data »).</p>
    <table><tr><th>Source</th><th>Fournisseur · licence</th><th>Couverture · acquisition</th><th>SCR · résolution</th><th>Variables</th><th>Limites connues</th></tr>${init.data_cards.map((c) => `
      <tr><td>${c.url ? `<a href="#" data-url="${c.url}">${c.name}</a>` : c.name}</td><td>${c.provider}<br><span style="color:var(--muted)">${c.license}</span></td><td>${c.time_coverage}<br><span style="color:var(--muted)">${c.acquisition}</span></td><td>${c.crs}<br><span style="color:var(--muted)">${c.resolution}</span></td><td>${c.variables}</td><td>${c.limitations}</td></tr>`).join("")}</table></div>`;
  $("#modal-x").onclick = () => (m.hidden = true);
  m.onclick = (e) => { if (e.target === m) m.hidden = true; };
  m.querySelectorAll<HTMLAnchorElement>("a[data-url]").forEach((a) => (a.onclick = (e) => { e.preventDefault(); openLink(a.dataset.url!); }));
}

async function recalibrate() {
  setBusy(1);
  try {
    const r = await api.calibrate({ ...buildReq(false), k: undefined, supp_factor: undefined, free: false });
    calib = { k: r.params.k, supp: r.params.supp_factor };
    ui.kMul = 1; ui.suppPct = Math.round(Math.sqrt(calib.supp) * 100);
    renderTab(); await runSims();
    toast(`<b>Recalage</b> : k = ${r.calibration.k.value.toFixed(3)} · efficacité de la lutte = ${n1(r.calibration.supp.value * 100)} % (${n0(r.elapsed_ms)} ms)`);
  } catch (e) { toast(`<b>Recalage impossible</b><br>${String((e as Error)?.message ?? e)}`); }
  finally { setBusy(-1); }
}

function renderSimResults() {
  if (tab !== "sim") return;
  const view = mode === "sup" ? sup : free;
  const info = document.getElementById("sim-info"); if (!info || !view) return;
  info.innerHTML = `Calcul : <b>${n0(view.resp.elapsed_ms)} ms</b> (${view.nx}×${view.ny} cellules)${ens ? ` · ensemble ${ens.resp.n} membres : <b>${n0(ens.resp.elapsed_ms)} ms</b>` : ""}.${isCase() ? `<br>Calage : k = ${calib.k.toFixed(3)} sur 800 ha (feu libre) ; efficacité de la lutte = ${n1(calib.supp * 100)} % sur 1 200 ha.` : `<br>Non calibré : k = 1 (FBP), pas de lutte.`}`;

  const area = (v: SimView | null, m: number) => (v ? at(v.resp.area_h, m) : 0);
  const rows = init.references.map((r) => {
    const s = area(sup, r.t_min), f = area(free, r.t_min), delta = (s - r.area_ha) / r.area_ha;
    const cls = Math.abs(delta) < 0.1 ? "good" : Math.abs(delta) < 0.35 ? "mid" : "bad";
    const role = r.role === "validation" ? `<span class="badge violet">validation</span>` : `<span class="badge teal">calage</span>`;
    const hint = r.role === "validation" && scenario === "main" ? `<div class="body" style="font-size:11px">foyer principal seul : passer à « deux foyers » pour comparer au total</div>` : "";
    return `<tr><td>${r.label}<br>${role}${hint}</td><td class="num">${n0(r.area_ha)}</td><td class="num ${cls}"><b>${n0(s)}</b><br><span style="font-size:10.5px">${delta >= 0 ? "+" : ""}${n0(delta * 100)} %</span></td><td class="num" style="color:var(--muted)">${n0(f)}</td></tr>`;
  }).join("");
  if (isCase() && init.references.length > 1) $("#checks").innerHTML = `<table><tr><th>Observation</th><th class="num">Cible ha</th><th class="num">Avec lutte</th><th class="num">Feu libre</th></tr>${rows}</table>
    <p class="note">Sans lutte, le modèle brûlerait ${n0(area(free, init.references[1].t_min))} ha à 22 h le 13/07 contre ~1 200 observés : l'écart mesure l'effet de l'intervention (hors modèle).</p>`;

  const cm = ens ? ens.resp.communes : null;
  const list = (cm ?? view.resp.communes.map((c) => ({ id: c.id, name: c.name, population: c.population, p_touch: 1, eta: [c.eta_min, c.eta_min, c.eta_min] as [number, number, number], evacuated: c.evacuated }))).slice(0, 14);
  $("#communes").innerHTML = list.length ? `<table><tr><th>Commune</th><th class="num">Hab.</th>${cm ? `<th class="num">P</th>` : ""}<th class="num">Arrivée</th></tr>${list.map((c) => `
    <tr data-c="${c.id}" style="cursor:pointer"><td>${c.name}${c.evacuated ? ` <span class="badge ember" title="citée comme évacuée par la presse">évacuée</span>` : ""}</td><td class="num">${n0(c.population)}</td>
    ${cm ? `<td class="num">${n0(c.p_touch * 100)} %${c.p_touch > 0 ? `<div class="bartrack"><i style="width:${c.p_touch * 100}%"></i></div>` : ""}</td>` : ""}<td class="num">${fmtFull(c.eta[1]).replace(/^\S+\s/, "")}</td></tr>`).join("")}</table>
    <p class="note">${cm ? "P = part des membres de l'ensemble où le feu atteint la commune ; arrivée = médiane." : "Première cellule de la commune atteinte par le feu simulé."} ${isCase() ? "« évacuée » : d'après la presse (Achères-la-Forêt, Le Vaudoué)." : ""}</p>` : `<p class="note">Aucune commune atteinte.</p>`;
  $("#communes").querySelectorAll<HTMLElement>("tr[data-c]").forEach((r) => (r.onclick = () => { const c = map.centroids.get(Number(r.dataset.c)); if (c) map.flyTo(c[0], c[1], 11.2); }));
}

// ---------------------------------------------------------------- onglet vigies
function renderCams(pane: HTMLElement) {
  const fires = init.events.filter((e) => e.lon != null && e.kind !== "earlier");
  if (!fires.find((f) => f.id === selectedFire)) selectedFire = fires[0].id;
  const ev = eventById(selectedFire);
  const [ws, wd] = windAt(init.weather.wind_ms, init.weather.wind_dir, Math.max(t, ev.t_min));
  const smokeTo = (wd + 180) % 360, lenKm = Math.min(25, ws * 10.8);
  const cams = init.cameras.map((c) => {
    const d = distKm(ev.lon!, ev.lat!, c.lon, c.lat), brg = bearing(c.lon, c.lat, ev.lon!, ev.lat!), bf = bearing(ev.lon!, ev.lat!, c.lon, c.lat);
    const diff = c.direction == null ? null : Math.abs(((brg - c.direction + 540) % 360) - 180);
    const inCone = d <= lenKm && Math.abs(((bf - smokeTo + 540) % 360) - 180) <= 22.5;
    return { c, d, brg, diff, sees: diff != null && diff <= 25 && d <= 15, inCone };
  }).sort((a, b) => a.d - b.d);
  const within = (km: number) => cams.filter((x) => x.d <= km).length;
  pane.innerHTML = `
    <h3>Caméras et détection visuelle</h3>
    <p class="note">Les ${init.cameras.length} caméras OpenStreetMap de la zone sont de la <b>vidéosurveillance</b> (rues, bâtiments), pas des vigies feu de forêt. Intérêt : montrer ce qu'un réseau de détection YOLO / SAM devrait couvrir, et ce qui manque.</p>
    <div class="row"><label>Foyer</label><select id="c-fire" style="grid-column:2/4">${fires.map((f) => `<option value="${f.id}" ${f.id === selectedFire ? "selected" : ""}>${f.label.split(":")[0]}</option>`).join("")}</select></div>
    <div class="kpis" style="padding:6px 0">
      <div class="kpi"><div class="l">à moins de 5 / 10 / 15 km</div><div class="v" style="font-size:17px">${within(5)} · ${within(10)} · ${within(15)}</div></div>
      <div class="kpi"><div class="l">dans le couloir de fumée</div><div class="v" style="font-size:17px">${cams.filter((x) => x.inCone).length}</div><div class="s">${n0(lenKm)} km sous le vent</div></div>
      <div class="kpi"><div class="l">azimut renseigné</div><div class="v" style="font-size:17px">${init.cameras.filter((c) => c.direction != null).length}</div><div class="s">sur ${init.cameras.length}</div></div>
      <div class="kpi"><div class="l">voient le foyer (±25°, 15 km)</div><div class="v" style="font-size:17px">${cams.filter((x) => x.sees).length}</div><div class="s">champ de vision connu</div></div>
    </div>
    <h3>Les 12 plus proches</h3>
    <table><tr><th>#OSM</th><th class="num">Dist.</th><th class="num">Vers le foyer</th><th>Visée</th></tr>${cams.slice(0, 12).map((x) => `
      <tr data-cam="${x.c.id}" style="cursor:pointer"><td>${x.c.id}</td><td class="num">${n1(x.d)} km</td><td class="num">${n0(x.brg)}°</td>
      <td>${x.c.direction == null ? `<span style="color:var(--dim)">inconnue</span>` : x.sees ? `<span class="good">oui (${n0(x.diff!)}°)</span>` : `<span class="bad">non</span>`}</td></tr>`).join("")}</table>
    <p class="note">Une détection fiable demande des caméras orientées vers le massif, à champ de vision connu, avec relief et couvert forestier pris en compte (non modélisés ici). L'espace <b>Vidéo · Détection</b> lance YOLO et SAM 3.1 sur une vidéo ou une photo, et peut transmettre une observation à la prévision.</p>`;
  ($("#c-fire") as HTMLSelectElement).onchange = (e) => { selectedFire = (e.target as HTMLSelectElement).value; renderTab(); const f = eventById(selectedFire); map.flyTo(f.lon!, f.lat!, 10.8); };
  pane.querySelectorAll<HTMLElement>("tr[data-cam]").forEach((r) => (r.onclick = () => { const c = init.cameras.find((x) => x.id === Number(r.dataset.cam)); if (c) map.flyTo(c.lon, c.lat, 13); }));
}
