import maplibregl from "maplibre-gl";
import "maplibre-gl/dist/maplibre-gl.css";
import * as api from "./api";
import type { CellSeries, NationalPayload } from "./types";
import { CLASS_COLORS, b64ToBytes, el, n0, n1, tToLocal } from "./util";

interface Env {
  /** crée une zone libre autour du point (heure locale de Paris « AAAA-MM-JJTHH:MM », vide = maintenant) et ouvre la carte */
  simulateHere: (lon: number, lat: number, tLocal: string) => void;
  toast: (html: string) => void;
  openLink: (url: string) => void;
}

const CLASS_NAMES = ["Très faible", "Faible", "Modéré", "Élevé", "Très élevé", "Extrême"];
const THRESHOLDS = [0, 5.2, 11.2, 21.3, 38, 50];
const RAMP: [number, number[]][] = [[0, [59, 130, 196]], [5.2, [63, 181, 142]], [11.2, [229, 195, 59]], [21.3, [240, 144, 47]], [38, [229, 73, 58]], [50, [181, 23, 158]], [70, [120, 10, 120]]];
const ramp = (v: number): number[] => { for (let i = 1; i < RAMP.length; i++) if (v <= RAMP[i][0]) { const [a, ca] = RAMP[i - 1], [b, cb] = RAMP[i], f = (v - a) / (b - a); return ca.map((c, k) => c * (1 - f) + cb[k] * f); } return RAMP[RAMP.length - 1][1]; };

/** Vue « France · Danger » : FWI national du jour et des 7 jours suivants, clic = détail et simulation locale. */
export function initFranceView(root: HTMLElement, env: Env) {
  let nat: NationalPayload | null = null;
  let day = 6;
  let center = "";
  let map: maplibregl.Map | null = null;
  let marker: maplibregl.Marker | null = null;
  let picked: { lon: number; lat: number } | null = null;
  let loading = false;
  let effis = false;
  let res = 1.0;
  const canvas = document.createElement("canvas");

  root.innerHTML = `
  <div id="fr-map" style="position:absolute;inset:0"></div>
  <aside class="left glass" id="fr-left" style="top:82px;bottom:14px;width:360px"><div class="pane" id="fr-lp"></div></aside>
  <aside class="right glass" id="fr-right" style="top:82px;bottom:14px;width:380px" hidden><div class="pane" id="fr-rp"></div></aside>`;
  const lp = root.querySelector("#fr-lp") as HTMLElement, rp = root.querySelector("#fr-rp") as HTMLElement, right = root.querySelector("#fr-right") as HTMLElement;

  const dayLabel = (d: string) => new Intl.DateTimeFormat("fr-FR", { weekday: "short", day: "numeric", month: "short" }).format(new Date(d + "T12:00:00Z"));

  function renderLeft() {
    const prog = `<div class="progress"><i id="fr-bar"></i></div><p class="note" id="fr-msg">Préparation…</p>`;
    if (!nat) {
      lp.innerHTML = `<h3>Danger d'incendie en France</h3>
        <p class="note">FWI canadien du jour et des 7 jours suivants, calculé à partir d'ERA5 puis des prévisions Open-Meteo, sur une grille nationale interpolée. <b>Carte de danger météo, pas une alerte</b> : elle ne dit ni où un feu démarrera ni sa gravité.</p>
        <div class="row" style="grid-template-columns:112px 1fr"><label>Résolution</label><select id="fr-res"><option value="1" ${res === 1 ? "selected" : ""}>1° (≈ 100 km, rapide)</option><option value="0.5" ${res === 0.5 ? "selected" : ""}>0,5° (≈ 55 km, précis)</option></select></div>
        <button class="btn primary" id="fr-go" ${loading ? "disabled" : ""}>${loading ? "Chargement…" : "Charger la carte du danger"}</button>
        ${loading ? prog : `<p class="note">Première fois : le téléchargement de l'archive ERA5 se fait par lots espacés (limite d'appels de l'API) : environ <b>${res === 1 ? "4 à 6" : "12 à 18"} minutes</b>, une seule fois. Ensuite le cache est complété en quelques secondes.</p>`}`;
      (lp.querySelector("#fr-res") as HTMLSelectElement | null)?.addEventListener("change", (e) => { res = Number((e.target as HTMLSelectElement).value); renderLeft(); });
      lp.querySelector("#fr-go")?.addEventListener("click", () => void load(false));
      return;
    }
    const s = nat.class_share[day], cls = (i: number) => `<tr><td><span style="color:${CLASS_COLORS[i]}">●</span> ${CLASS_NAMES[i]} <span style="color:var(--dim)">(FWI ≥ ${THRESHOLDS[i]})</span></td><td class="num">${n0(s[i] * 100)} %</td></tr>`;
    lp.innerHTML = `<h3>Danger d'incendie en France</h3>
      <div style="display:flex;align-items:center;gap:8px;margin:6px 0">
        <button class="btn small" id="fr-prev">◀</button>
        <div style="flex:1;text-align:center"><b style="font-size:15px;text-transform:capitalize">${dayLabel(nat.days[day])}</b>${day === nat.today_idx ? ` <span class="badge ember">aujourd'hui</span>` : nat.today_idx < 0 || day < nat.today_idx ? ` <span class="badge">passé</span>` : ` <span class="badge violet">prévision J+${day - nat.today_idx}</span>`}</div>
        <button class="btn small" id="fr-next">▶</button></div>
      <input type="range" id="fr-day" min="0" max="${nat.days.length - 1}" value="${day}" style="width:100%">
      <div style="display:flex;justify-content:space-between;color:var(--dim);font-size:10px"><span>${dayLabel(nat.days[0])}</span><span>${dayLabel(nat.days[nat.days.length - 1])}</span></div>
      <div class="row wide" style="margin-top:8px"><label>Autre période</label><input type="date" id="fr-center" min="${nat.season_first}" max="${nat.season_last}" value="${center || nat.days[day]}"></div>
      <div style="display:flex;gap:8px"><button class="btn small" id="fr-today">Aujourd'hui</button><span class="note" style="margin:0;align-self:center">saison ${nat.season_first.slice(5).replace("-", "/")} → ${nat.season_last.slice(5).replace("-", "/")}</span></div>
      <h3>Répartition de la surface</h3>
      <table>${[0, 1, 2, 3, 4, 5].map(cls).join("")}</table>
      <p class="note">FWI maximal du jour : <b>${n1(nat.max_fwi[day])}</b>.</p>
      <label class="toggle"><input type="checkbox" id="fr-effis" ${effis ? "checked" : ""}><span class="sw"></span><span class="lab">Comparer avec EFFIS<br><span class="sub">FWI Météo-France 0,1° (WMS Copernicus, même date)</span></span></label>
      <h3>Lecture</h3>
      <p class="note">Cliquez la carte : détail du point (météo, FFMC/DMC/DC/ISI/BUI, FWI sur 14 jours) et <b>« Simuler un feu ici »</b> (zone de 40 km, combustibles BD Forêt, relief, météo ; non calibrée).</p>
      <h3>Méthode et limites</h3>
      <p class="note">${nat.nodes} nœuds de ${nat.res_deg}° (ERA5 jusqu'à J-6, prévisions ensuite) interpolés sur 0,1°. Mise à jour : ${nat.updated_utc.replace("T", " ")} UTC. Le FWI à midi solaire ne voit pas les départs de feu (causes humaines, foudre) ni la végétation locale ; EFFIS et Météo-France publient la référence officielle.${nat.partial ? `<br><span class="mid">Données partielles : ${nat.partial}</span>` : ""}</p>
      <div style="display:flex;gap:8px;flex-wrap:wrap"><button class="btn small" id="fr-refresh">Actualiser</button></div>`;
    (lp.querySelector("#fr-center") as HTMLInputElement).onchange = (e) => { const v = (e.target as HTMLInputElement).value; if (v) void recenter(v); };
    lp.querySelector("#fr-today")!.addEventListener("click", () => void recenter(""));
    lp.querySelector("#fr-prev")!.addEventListener("click", () => setDay(day - 1));
    lp.querySelector("#fr-next")!.addEventListener("click", () => setDay(day + 1));
    (lp.querySelector("#fr-day") as HTMLInputElement).oninput = (e) => setDay(Number((e.target as HTMLInputElement).value));
    (lp.querySelector("#fr-effis") as HTMLInputElement).onchange = (e) => { effis = (e.target as HTMLInputElement).checked; applyEffis(); };
    lp.querySelector("#fr-refresh")!.addEventListener("click", () => void load(true));
  }

  function setDay(d: number) {
    if (!nat) return; day = Math.max(0, Math.min(nat.days.length - 1, d)); paint(); renderLeft(); applyEffis(); if (picked) void showCell(picked.lon, picked.lat, false);
  }

  /** recharge les 14 jours autour d'une date (vide = aujourd'hui) à partir du cache : aucun appel réseau */
  async function recenter(d: string) {
    if (!nat) return;
    try {
      nat = await api.nationalPayload(d);
      center = d;
      day = d ? Math.max(0, nat.center_idx) : Math.max(0, nat.today_idx);
      paint(); renderLeft(); applyEffis(); if (picked) void showCell(picked.lon, picked.lat, false);
    } catch (e) { env.toast(`<b>Date indisponible</b><br>${String((e as Error)?.message ?? e)}`); }
  }

  function paint() {
    if (!nat || !map) return;
    const { nx, ny } = nat.grid, raw = b64ToBytes(nat.fwi_b64[day]), img = new ImageData(nx, ny);
    for (let i = 0; i < nx * ny; i++) {
      const b = raw[i]; if (b === 255) continue;
      const c = ramp(b / 2.5); img.data[i * 4] = c[0]; img.data[i * 4 + 1] = c[1]; img.data[i * 4 + 2] = c[2]; img.data[i * 4 + 3] = 215;
    }
    canvas.width = nx; canvas.height = ny; canvas.getContext("2d")!.putImageData(img, 0, 0);
    const src = map.getSource("fwi") as unknown as { play(): void; pause(): void } | undefined;
    if (src) { src.play(); requestAnimationFrame(() => requestAnimationFrame(() => src.pause())); }
  }

  function applyEffis() {
    if (!map || !nat || !map.getLayer("effis")) return;
    const url = `https://maps.effis.emergency.copernicus.eu/effis?service=WMS&request=GetMap&version=1.3.0&layers=mf010.fwi&styles=&format=image/png&transparent=true&crs=EPSG:3857&width=256&height=256&bbox={bbox-epsg-3857}&time=${nat.days[day]}`;
    const s = map.getSource("effis") as maplibregl.RasterTileSource | undefined;
    if (s && "setTiles" in s) (s as unknown as { setTiles(t: string[]): void }).setTiles([url]);
    map.setLayoutProperty("effis", "visibility", effis ? "visible" : "none");
    map.setLayoutProperty("fwi-layer", "visibility", "visible");
    map.setPaintProperty("fwi-layer", "raster-opacity", effis ? 0.55 : 0.85);
  }

  async function load(force: boolean) {
    if (loading) return;
    loading = true; renderLeft();
    try {
      nat = await api.nationalLoad(res, force, (pct, msg) => {
        const bar = root.querySelector("#fr-bar") as HTMLElement | null, m = root.querySelector("#fr-msg") as HTMLElement | null;
        if (bar && pct >= 0) bar.style.width = `${pct}%`; if (m) m.textContent = msg;
      });
      center = ""; day = Math.max(0, nat.today_idx);
      await ensureMap();
      const g = nat.grid;
      (map!.getSource("fwi") as unknown as { setCoordinates(c: number[][]): void }).setCoordinates([[g.lon_min, g.lat_max], [g.lon_max, g.lat_max], [g.lon_max, g.lat_min], [g.lon_min, g.lat_min]]);
      (map!.getSource("dept") as maplibregl.GeoJSONSource).setData(nat.departements);
      paint(); applyEffis();
    } catch (e) { env.toast(`<b>Carte nationale impossible</b><br>${String((e as Error)?.message ?? e)}`); }
    finally { loading = false; renderLeft(); }
  }

  async function ensureMap() {
    if (map) { map.resize(); return; }
    map = new maplibregl.Map({
      container: root.querySelector("#fr-map") as HTMLElement, style: "https://tiles.openfreemap.org/styles/dark", center: [2.6, 46.6], zoom: 5.1, minZoom: 4, maxZoom: 12,
      attributionControl: { compact: true },
    });
    map.addControl(new maplibregl.NavigationControl({ showCompass: false }), "bottom-right");
    await new Promise<void>((res2) => map!.on("load", () => res2()));
    const g = nat?.grid ?? { lon_min: -5.2, lon_max: 9.8, lat_min: 41.1, lat_max: 51.3 };
    map.addSource("effis", { type: "raster", tiles: ["https://maps.effis.emergency.copernicus.eu/effis?service=WMS&request=GetMap&version=1.3.0&layers=mf010.fwi&styles=&format=image/png&transparent=true&crs=EPSG:3857&width=256&height=256&bbox={bbox-epsg-3857}&time=2026-01-01"], tileSize: 256, attribution: "EFFIS / Copernicus" });
    map.addLayer({ id: "effis", type: "raster", source: "effis", layout: { visibility: "none" }, paint: { "raster-opacity": 0.8 } });
    map.addSource("fwi", { type: "canvas", canvas, coordinates: [[g.lon_min, g.lat_max], [g.lon_max, g.lat_max], [g.lon_max, g.lat_min], [g.lon_min, g.lat_min]], animate: false } as never);
    map.addLayer({ id: "fwi-layer", type: "raster", source: "fwi", paint: { "raster-opacity": 0.85, "raster-fade-duration": 0, "raster-resampling": "linear" } });
    map.addSource("dept", { type: "geojson", data: { type: "FeatureCollection", features: [] } });
    map.addLayer({ id: "dept-line", type: "line", source: "dept", paint: { "line-color": "rgba(255,255,255,0.28)", "line-width": 0.6 } });
    map.on("click", (e) => void showCell(e.lngLat.lng, e.lngLat.lat, true));
    map.getCanvas().style.cursor = "crosshair";
  }

  async function showCell(lon: number, lat: number, fly: boolean) {
    if (!nat || !map) return;
    picked = { lon, lat };
    marker?.remove(); const n = el("div", "fire-marker active"); marker = new maplibregl.Marker({ element: n }).setLngLat([lon, lat]).addTo(map);
    if (fly) map.easeTo({ center: [lon, lat], zoom: Math.max(map.getZoom(), 6.5), duration: 600, padding: { left: 360, right: 380, top: 0, bottom: 0 } });
    right.hidden = false;
    rp.innerHTML = `<span class="spin"></span>lecture…`;
    let cs: CellSeries;
    try { cs = await api.nationalCell(lon, lat, nat.days[Math.min(day, nat.days.length - 1)]); } catch (e) { rp.innerHTML = `<p class="note bad">${String((e as Error)?.message ?? e)}</p>`; return; }
    const sel = nat.days[day], row = cs.rows.find((r) => r.date === sel);
    const defaultLocal = `${sel}T14:00`;
    rp.innerHTML = `
      <h3>Point choisi</h3>
      <p class="note">${lat.toFixed(3)}°N, ${lon.toFixed(3)}°E · nœud de calcul le plus proche à ${n0(cs.dist_km)} km (${cs.node_lat.toFixed(1)}°N, ${cs.node_lon.toFixed(1)}°E)</p>
      <canvas id="fr-chart" style="width:100%;height:130px"></canvas>
      ${row ? `<table style="margin-top:6px"><tr><td>FWI (${dayLabel(sel)})</td><td class="num"><b style="color:${CLASS_COLORS[row.class]}">${n1(row.fwi)} · ${CLASS_NAMES[row.class]}</b></td></tr>
        <tr><td>T · HR · vent à midi solaire</td><td class="num">${n0(row.temp)} °C · ${n0(row.rh)} % · ${n0(row.wind_kmh)} km/h</td></tr><tr><td>Pluie sur 24 h</td><td class="num">${n1(row.rain24)} mm</td></tr>
        <tr><td>FFMC · DMC · DC</td><td class="num">${n0(row.ffmc)} · ${n0(row.dmc)} · ${n0(row.dc)}</td></tr><tr><td>ISI · BUI</td><td class="num">${n1(row.isi)} · ${n0(row.bui)}</td></tr></table>` : ""}
      <h3>Simuler un feu ici</h3>
      <p class="note">Zone de 40 km autour du point : combustibles BD Forêt, relief RGE ALTI, communes, météo (ERA5 puis prévisions). <b>Non calibrée</b> : coefficients FBP par défaut, sans lutte.</p>
      <div class="row wide"><label>Départ (heure locale)</label><input type="datetime-local" id="fr-t" value="${defaultLocal}"></div>
      <div style="display:flex;gap:8px;flex-wrap:wrap"><button class="btn primary" id="fr-sim">Simuler un départ à cette date</button><button class="btn" id="fr-now">Maintenant</button></div>
      <p class="note">Le jour affiché (${dayLabel(sel)}) est repris à 14 h, heure de pointe habituelle. Les prévisions vont jusqu'à 15 jours.</p>`;
    drawChart(rp.querySelector("#fr-chart") as HTMLCanvasElement, cs, sel);
    rp.querySelector("#fr-sim")!.addEventListener("click", () => env.simulateHere(lon, lat, (rp.querySelector("#fr-t") as HTMLInputElement).value));
    rp.querySelector("#fr-now")!.addEventListener("click", () => env.simulateHere(lon, lat, ""));
  }

  function drawChart(cv: HTMLCanvasElement, cs: CellSeries, sel: string) {
    const dpr = window.devicePixelRatio || 1, r = cv.getBoundingClientRect(); cv.width = Math.round(r.width * dpr); cv.height = Math.round(r.height * dpr);
    const c = cv.getContext("2d")!; c.setTransform(dpr, 0, 0, dpr, 0, 0); const W = r.width, H = r.height, bw = (W - 30) / cs.rows.length, maxv = Math.max(40, ...cs.rows.map((x) => x.fwi));
    c.font = "10px -apple-system, system-ui"; c.textBaseline = "middle";
    c.strokeStyle = "rgba(255,255,255,0.08)"; for (const th of THRESHOLDS.slice(1)) { const y = H - 22 - (th / maxv) * (H - 38); if (y > 6) { c.beginPath(); c.moveTo(26, y); c.lineTo(W, y); c.stroke(); c.fillStyle = "#5d6b7a"; c.textAlign = "right"; c.fillText(String(th), 22, y); } }
    cs.rows.forEach((row, i) => {
      const h = (row.fwi / maxv) * (H - 38), x = 28 + i * bw; c.fillStyle = CLASS_COLORS[row.class]; c.globalAlpha = row.date === sel ? 1 : 0.65; c.fillRect(x, H - 22 - h, bw - 2, Math.max(1, h)); c.globalAlpha = 1;
      if (i % 3 === 0 || row.date === sel) { c.fillStyle = row.date === sel ? "#fff" : "#8796a6"; c.textAlign = "center"; c.fillText(row.date.slice(8) + "/" + row.date.slice(5, 7), x + bw / 2, H - 8); }
    });
    c.textAlign = "left"; c.fillStyle = "#8796a6"; c.fillText("FWI quotidien (midi solaire)", 30, 8);
  }

  // l'import de tToLocal sert à préremplir des dates locales si besoin
  void tToLocal;
  renderLeft();
  window.addEventListener("fw:view", (e) => { if ((e as CustomEvent).detail === "france") { void ensureMap().then(() => { map?.resize(); if (nat) paint(); }); } });
}
