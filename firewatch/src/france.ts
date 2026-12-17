import maplibregl from "maplibre-gl";
import "maplibre-gl/dist/maplibre-gl.css";
import * as api from "./api";
import type { EffisCollection, EffisProps } from "./types";
import { clamp, el, n0, n1 } from "./util";

interface Env {
  /** zone libre autour du point, départ à l'heure locale « AAAA-MM-JJTHH:MM » */
  simulateHere: (lon: number, lat: number, tLocal: string) => void;
  openCase: () => void;
  toast: (html: string) => void;
  openLink: (url: string) => void;
}

type Layer = "sat" | "hot" | "fires" | "fwi" | "mtg";
const GIBS_SAT = (d: string) => `https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/VIIRS_NOAA20_CorrectedReflectance_TrueColor/default/${d}/GoogleMapsCompatible_Level9/{z}/{y}/{x}.jpeg`;
const GIBS_HOT = (t: string) => "https://gibs.earthdata.nasa.gov/wms/epsg3857/best/wms.cgi?SERVICE=WMS&REQUEST=GetMap&VERSION=1.3.0"
  + "&LAYERS=VIIRS_NOAA20_Thermal_Anomalies_375m_All,VIIRS_NOAA21_Thermal_Anomalies_375m_All&STYLES=&FORMAT=image/png&TRANSPARENT=true"
  + `&CRS=EPSG:3857&WIDTH=256&HEIGHT=256&BBOX={bbox-epsg-3857}&TIME=${t}`;
const EFFIS_FWI = (d: string) => "https://maps.effis.emergency.copernicus.eu/effis?service=WMS&request=GetMap&version=1.3.0&layers=mf010.fwi&styles="
  + `&format=image/png&transparent=true&crs=EPSG:3857&width=256&height=256&bbox={bbox-epsg-3857}&time=${d}`;
/** Météosat de troisième génération (MTG-I1, imageur FCI), EUMETView : une image toutes les 10 min sur l'Europe et l'Afrique. */
const MTG_LAYERS = { fire: { id: "rgb_firetemperature", from: "2025-08-05", label: "température du feu" }, true: { id: "rgb_truecolour", from: "2024-09-23", label: "couleurs vraies" } } as const;
type MtgMode = keyof typeof MTG_LAYERS;
const MTG_WMS = "https://view.eumetsat.int/geoserver/wms?service=WMS&version=1.3.0&request=GetMap&styles=&format=image/png";
const MTG_TILES = (mode: MtgMode, time: string) => `${MTG_WMS}&transparent=true&layers=mtg_fd:${MTG_LAYERS[mode].id}&crs=EPSG:3857&width=256&height=256&bbox={bbox-epsg-3857}&time=${time}`;
/** Signal feu d'un point, canal 3,8 µm (rouge de la composition « température du feu »), fenêtre d'environ 20 km :
 *  écart entre le pixel le plus chaud et la médiane >= 70, et pixel le plus chaud >= 150. La seconde condition écarte le sol
 *  chauffé par le soleil quand des nuages froids font baisser la médiane. Validation : python/eval_mtg.py. */
const MTG_THR = 70, MTG_ABS = 150;
const FWI_COLORS = ["#3b82c4", "#3fb58e", "#e5c33b", "#f0902f", "#e5493a", "#b5179e"];
/** couleur d'un feu selon son âge (jours écoulés depuis sa détection) */
const AGE_STOPS: [number, string][] = [[0, "#ffe08a"], [2, "#ff8a3d"], [10, "#e0452b"], [45, "#9b2a22"], [150, "#5a1d1d"]];

const MONTHS = ["janv.", "févr.", "mars", "avr.", "mai", "juin", "juil.", "août", "sept.", "oct.", "nov.", "déc."];
const ymd = (d: Date) => d.toISOString().slice(0, 10);
const dayDate = (year: number, i: number) => new Date(Date.UTC(year, 0, 1 + i));
const doyOf = (iso: string) => Math.round((Date.parse(iso.slice(0, 10) + "T00:00:00Z") - Date.UTC(Number(iso.slice(0, 4)), 0, 1)) / 86400000);
const fmtLong = (d: Date) => new Intl.DateTimeFormat("fr-FR", { weekday: "long", day: "numeric", month: "long", year: "numeric", timeZone: "UTC" }).format(d);
const fmtShort = (d: Date) => new Intl.DateTimeFormat("fr-FR", { day: "numeric", month: "short", timeZone: "UTC" }).format(d);

/** Vue « France » : feux cartographiés (EFFIS), points chauds VIIRS et image satellite du jour, au fil de l'année. */
export function initFranceView(root: HTMLElement, env: Env) {
  const now = new Date();
  const S = {
    year: 2026, day: doyOf("2026-07-13"), nDays: 365, playing: false, speed: 2,
    on: { sat: true, hot: true, fires: true, fwi: false, mtg: false } as Record<Layer, boolean>,
    minute: 15 * 60 + 30, mtgMode: "fire" as MtgMode,
    series: null as null | { lon: number; lat: number; iso: string; pts: ({ mx: number; md: number } | null)[]; done: number },
    hotWindow: 1, data: null as EffisCollection | null, loading: false, err: "",
    daily: [] as { n: number; ha: number }[], cum: [] as number[],
  };
  let map: maplibregl.Map | null = null, ready = false, hover = -1, baseLayers: string[] = [];

  root.classList.add("mapview");
  root.innerHTML = `
    <aside class="side" id="fr-side"></aside>
    <div class="mapcell"><div id="fr-map"></div><div class="maptools"><button class="btn icon float" id="fr-fold" title="Masquer / afficher le panneau">☰</button></div>
      <div class="mapcard legendbox" id="fr-legend"></div></div>
    <section class="bottom">
      <div class="tl-ctrl">
        <div class="now" id="fr-now">--</div>
        <div class="row2"><button class="btn icon" id="fr-play" title="Lecture / pause (espace)">▶</button>
          <select id="fr-speed" title="Vitesse"><option value="1">1 j/s</option><option value="2" selected>2 j/s</option><option value="5">5 j/s</option><option value="10">10 j/s</option></select></div>
        <div class="row2"><select id="fr-year" title="Année">${Array.from({ length: now.getUTCFullYear() - 2016 }, (_, k) => now.getUTCFullYear() - k).map((y) => `<option ${y === S.year ? "selected" : ""}>${y}</option>`).join("")}</select>
          <button class="btn small" id="fr-today" title="Dernier jour disponible">Auj.</button></div>
      </div>
      <canvas id="fr-tl"></canvas>
    </section>`;
  const q = <T extends HTMLElement>(id: string) => root.querySelector(`#${id}`) as T;
  const side = q("fr-side"), tl = q<HTMLCanvasElement>("fr-tl"), tip = document.getElementById("tip")!;
  const curDate = () => dayDate(S.year, S.day);
  const curIso = () => ymd(curDate());
  const hhmm = (m: number) => `${String(Math.floor(m / 60)).padStart(2, "0")}:${String(m % 60).padStart(2, "0")}`;
  /** heure de Paris (UTC+1, +2 en été : dernier dimanche de mars au dernier dimanche d'octobre) */
  const parisOffset = (d: Date) => { const y = d.getUTCFullYear(), lastSun = (m: number) => { const x = new Date(Date.UTC(y, m + 1, 0)); return x.getUTCDate() - x.getUTCDay(); }; const t = d.getTime(); return t >= Date.UTC(y, 2, lastSun(2), 1) && t < Date.UTC(y, 9, lastSun(9), 1) ? 120 : 60; };
  const mtgTime = () => `${curIso()}T${hhmm(S.minute)}:00Z`;
  const mtgAvail = () => curIso() >= MTG_LAYERS[S.mtgMode].from;

  // ------------------------------------------------------------------ données EFFIS
  async function loadYear(y: number) {
    S.year = y; S.loading = true; S.err = ""; S.data = null;
    const last = y === now.getUTCFullYear() ? doyOf(ymd(now)) : (Date.UTC(y + 1, 0, 1) - Date.UTC(y, 0, 1)) / 86400000 - 1;
    S.nDays = last + 1; S.day = clamp(S.day, 0, last);
    renderSide(); drawTl();
    try {
      const d = await api.effisFires(y);
      d.features.forEach((f) => (f.properties.doy = doyOf(f.properties.date)));
      S.data = d;
    } catch (e) { S.err = String((e as Error)?.message ?? e); }
    S.loading = false;
    S.daily = Array.from({ length: S.nDays }, () => ({ n: 0, ha: 0 }));
    for (const f of S.data?.features ?? []) { const i = f.properties.doy!; if (i >= 0 && i < S.nDays) { S.daily[i].n++; S.daily[i].ha += f.properties.area_ha; } }
    let c = 0; S.cum = S.daily.map((d) => (c += d.ha));
    pushData(); update();
  }

  // ------------------------------------------------------------------ carte
  function ensureMap() {
    if (map) { map.resize(); return; }
    map = new maplibregl.Map({
      container: q("fr-map"), style: "https://tiles.openfreemap.org/styles/dark", bounds: [[-5.3, 41.2], [9.8, 51.2]],
      minZoom: 3.5, maxZoom: 13, attributionControl: { compact: true },
    });
    map.addControl(new maplibregl.NavigationControl({ showCompass: false }), "top-right");
    map.addControl(new maplibregl.ScaleControl({ unit: "metric" }), "bottom-left");
    map.on("load", () => {
      const m = map!;
      const before = m.getStyle().layers.find((l) => l.type === "symbol")?.id;   // les rasters passent sous les noms de lieux
      // sous l'image satellite, le fond vectoriel (eau, occupation du sol, routes) masquerait l'image : on ne garde que frontières et noms
      baseLayers = m.getStyle().layers.filter((l) => (l.type === "fill" || l.type === "line" || l.type === "fill-extrusion") && !/boundary|admin/.test(l.id)).map((l) => l.id);
      m.addSource("sat", { type: "raster", tiles: [GIBS_SAT(curIso())], tileSize: 256, maxzoom: 9, attribution: "NASA GIBS / VIIRS NOAA-20" });
      m.addLayer({ id: "sat", type: "raster", source: "sat", paint: { "raster-opacity": 0.9, "raster-fade-duration": 0 } }, before);
      m.addSource("mtg", { type: "raster", tiles: [MTG_TILES(S.mtgMode, mtgTime())], tileSize: 256, maxzoom: 8, attribution: "EUMETSAT / MTG-FCI (EUMETView)" });
      m.addLayer({ id: "mtg", type: "raster", source: "mtg", layout: { visibility: "none" }, paint: { "raster-opacity": 0.92, "raster-fade-duration": 0 } }, before);
      m.addSource("fwi", { type: "raster", tiles: [EFFIS_FWI(curIso())], tileSize: 256, attribution: "EFFIS / Météo-France" });
      m.addLayer({ id: "fwi", type: "raster", source: "fwi", layout: { visibility: "none" }, paint: { "raster-opacity": 0.6, "raster-fade-duration": 0 } }, before);
      m.addSource("fires", { type: "geojson", data: { type: "FeatureCollection", features: [] } });
      m.addSource("fires-pt", { type: "geojson", data: { type: "FeatureCollection", features: [] } });
      m.addLayer({ id: "fires-fill", type: "fill", source: "fires", paint: { "fill-opacity": 0.75 } });
      m.addLayer({ id: "fires-line", type: "line", source: "fires", paint: { "line-color": "#ffd2b8", "line-width": 0.6, "line-opacity": 0.6 }, minzoom: 8 });
      m.addLayer({ id: "fires-pt", type: "circle", source: "fires-pt", maxzoom: 9.5, paint: {
        "circle-radius": ["interpolate", ["linear"], ["sqrt", ["get", "area_ha"]], 0, 2, 10, 4, 40, 9, 100, 16],
        "circle-stroke-color": "rgba(0,0,0,0.6)", "circle-stroke-width": 0.8 } });
      m.addSource("series-pt", { type: "geojson", data: { type: "FeatureCollection", features: [] } });
      m.addSource("hot", { type: "raster", tiles: [GIBS_HOT(curIso())], tileSize: 256, attribution: "NASA FIRMS / GIBS, VIIRS 375 m" });
      m.addLayer({ id: "hot", type: "raster", source: "hot", paint: { "raster-opacity": 1, "raster-fade-duration": 0 } });
      m.addLayer({ id: "series-pt", type: "circle", source: "series-pt", paint: { "circle-radius": 7, "circle-color": "rgba(0,0,0,0)", "circle-stroke-color": "#5aa9ff", "circle-stroke-width": 2 } });

      const showFire = (e: maplibregl.MapLayerMouseEvent) => {
        const p = e.features?.[0]?.properties as EffisProps | undefined; if (!p) return;
        popupFire(p, [e.lngLat.lng, e.lngLat.lat]);
      };
      m.on("click", "fires-fill", showFire); m.on("click", "fires-pt", showFire);
      for (const l of ["fires-fill", "fires-pt"]) { m.on("mouseenter", l, () => (m.getCanvas().style.cursor = "pointer")); m.on("mouseleave", l, () => (m.getCanvas().style.cursor = "")); }
      m.on("click", (e) => {
        if (m.queryRenderedFeatures(e.point, { layers: ["fires-fill", "fires-pt"] }).length) return;
        popupPoint(e.lngLat.lng, e.lngLat.lat);
      });
      const caseEl = el("div", "case-marker", "Cas d'étude : Fontainebleau 2026");
      caseEl.title = "Ouvrir la simulation calibrée du feu de juillet 2026";
      caseEl.onclick = (ev) => { ev.stopPropagation(); env.openCase(); };
      new maplibregl.Marker({ element: caseEl, anchor: "left", offset: [10, 0] }).setLngLat([2.556, 48.383]).addTo(m);
      ready = true; pushData(); update();
    });
  }

  function popupFire(p: EffisProps, ll: [number, number]) {
    if (!map) return;
    const d = new Date(p.time);
    new maplibregl.Popup({ offset: 6, maxWidth: "290px" }).setLngLat(ll).setHTML(
      `<b>${p.commune ?? "Commune inconnue"}</b>${p.province ? ` <span style="color:var(--muted)">(${p.province})</span>` : ""}<br>
      Détecté le ${new Intl.DateTimeFormat("fr-FR", { day: "numeric", month: "long", year: "numeric", hour: "2-digit", minute: "2-digit" }).format(d)}<br>
      Surface cartographiée : <b>${n0(p.area_ha)} ha</b><br>
      <span style="color:var(--muted)">Forêt ${n0(p.forest_pct)} % · landes et maquis ${n0(p.shrub_pct)} % · cultures ${n0(p.agri_pct)} %</span><br>
      <span style="color:var(--dim)">EFFIS, feu n° ${p.id}</span>`).addTo(map);
  }
  function popupPoint(lon: number, lat: number) {
    if (!map) return;
    const box = el("div", "", `<b>${lat.toFixed(3)}° N, ${lon.toFixed(3)}° E</b><br><span style="color:var(--muted)">${fmtLong(curDate())}</span>
      <p class="note">Simulation locale non calibrée : zone de 40 km, combustibles BD Forêt, relief, météo ERA5 puis prévisions.</p>`);
    const b = el("button", "btn small primary", "Simuler un départ de feu ici (14 h)");
    b.onclick = () => env.simulateHere(lon, lat, `${curIso()}T14:00`);
    box.appendChild(b);
    if (curIso() >= MTG_LAYERS.fire.from) {
      const b2 = el("button", "btn small", "Signal Météosat de la journée (10 min)"); b2.style.marginTop = "6px";
      b2.onclick = () => { pop.remove(); void loadSeries(lon, lat); };
      box.appendChild(b2);
    }
    const pop = new maplibregl.Popup({ offset: 6, maxWidth: "280px" }).setLngLat([lon, lat]).setDOMContent(box).addTo(map);
  }

  // ------------------------------------------------------------------ Météosat : série d'un point sur une journée
  /** une image 24 x 24 px autour du point (environ 20 x 22 km) ; renvoie le maximum et la médiane du canal 3,8 µm */
  async function mtgStats(lon: number, lat: number, time: string): Promise<{ mx: number; md: number } | null> {
    const u = `${MTG_WMS}&layers=mtg_fd:${MTG_LAYERS.fire.id}&crs=EPSG:4326&bbox=${lat - 0.1},${lon - 0.14},${lat + 0.1},${lon + 0.14}&width=24&height=24&time=${time}`;
    try {
      const r = await fetch(u); if (!r.ok || !(r.headers.get("content-type") ?? "").startsWith("image/")) return null;
      const bmp = await createImageBitmap(await r.blob()), c = document.createElement("canvas"); c.width = bmp.width; c.height = bmp.height;
      const x = c.getContext("2d", { willReadFrequently: true })!; x.drawImage(bmp, 0, 0);
      const d = x.getImageData(0, 0, c.width, c.height).data, red: number[] = [];
      for (let i = 0; i < d.length; i += 4) red.push(d[i]);
      red.sort((a, b) => a - b);
      return { mx: red[red.length - 1], md: red[Math.floor(red.length / 2)] };
    } catch { return null; }
  }
  async function loadSeries(lon: number, lat: number) {
    const iso = curIso(), ser = { lon, lat, iso, pts: Array<{ mx: number; md: number } | null>(144).fill(null), done: 0 };
    S.series = ser; S.on.mtg = true; S.mtgMode = "fire";
    (map?.getSource("series-pt") as maplibregl.GeoJSONSource | undefined)?.setData({ type: "FeatureCollection", features: [{ type: "Feature", geometry: { type: "Point", coordinates: [lon, lat] }, properties: {} }] });
    update();
    let next = 0;
    const worker = async () => { while (next < 144 && S.series === ser) { const k = next++; ser.pts[k] = await mtgStats(lon, lat, `${iso}T${hhmm(k * 10)}:00Z`); ser.done++; if (ser.done % 6 === 0 || ser.done === 144) renderSeries(); } };
    await Promise.all(Array.from({ length: 6 }, worker));
    renderSeries();
  }
  function renderSeries() {
    const box = side.querySelector<HTMLElement>("#fr-series"); if (!box) return;
    const s = S.series;
    if (!s) { box.innerHTML = `<p class="note">Cliquez un point de la carte, puis « Signal Météosat de la journée » : écart entre le pixel le plus chaud et son voisinage (canal 3,8 µm), toutes les 10 min.</p>`; return; }
    const fire = (p: { mx: number; md: number } | null) => !!p && p.mx - p.md >= MTG_THR && p.mx >= MTG_ABS;
    const ctr = s.pts.map((p) => (p ? p.mx - p.md : null));
    const first = s.pts.findIndex(fire), peak = ctr.reduce<number>((b, v, i) => (v != null && v > (ctr[b] ?? -1) ? i : b), 0);
    box.innerHTML = `<p class="note" style="margin-top:0"><b>${s.lat.toFixed(3)}° N, ${s.lon.toFixed(3)}° E</b>, ${fmtShort(new Date(s.iso + "T00:00:00Z"))} ${s.iso.slice(0, 4)}${s.done < 144 ? ` <span class="spin"></span>${s.done} / 144` : ""}</p>
      <canvas id="fr-series-c" style="width:100%;height:96px;cursor:pointer" title="Cliquer pour afficher cette heure"></canvas>
      <p class="note">${first >= 0 ? `<span class="bad">Signal feu</span> dès <b>${hhmm(first * 10)} UTC</b> (${hhmm((first * 10 + parisOffset(new Date(s.iso + "T12:00:00Z"))) % 1440)} à Paris), écart maximal ${ctr[peak]} à ${hhmm(peak * 10)} UTC.` : s.done < 144 ? "Calcul en cours." : "Aucun signal feu ce jour-là."}
      Bleu : écart pixel le plus chaud - médiane ; gris : pixel le plus chaud. Signal feu (points rouges) : écart ≥ ${MTG_THR} (pointillé) et pixel ≥ ${MTG_ABS}. Nuages : pas de mesure possible.</p>`;
    const cv = box.querySelector<HTMLCanvasElement>("#fr-series-c")!, dpr = window.devicePixelRatio || 1, r = cv.getBoundingClientRect();
    cv.width = Math.round(r.width * dpr); cv.height = Math.round(r.height * dpr);
    const c = cv.getContext("2d")!; c.setTransform(dpr, 0, 0, dpr, 0, 0);
    const W = r.width, H = r.height, L = 26, B = 14, x = (k: number) => L + (k / 143) * (W - L - 4), y = (v: number) => H - B - (v / 255) * (H - B - 4);
    c.font = "10px Inter, system-ui, sans-serif"; c.fillStyle = "#8b97a5"; c.textAlign = "center"; c.textBaseline = "middle";
    for (const h of [0, 6, 12, 18, 24]) c.fillText(`${h}h`, x(Math.min(143, h * 6)), H - 6);
    c.textAlign = "right"; c.fillText("255", L - 4, y(255)); c.fillText("0", L - 4, y(0));
    c.strokeStyle = "rgba(255,90,60,0.7)"; c.setLineDash([3, 3]); c.beginPath(); c.moveTo(L, y(MTG_THR)); c.lineTo(W - 4, y(MTG_THR)); c.stroke(); c.setLineDash([]);
    const line = (vals: (number | null)[], col: string, w: number) => { c.strokeStyle = col; c.lineWidth = w; c.beginPath(); let st = false; vals.forEach((v, k) => { if (v == null) { st = false; return; } st ? c.lineTo(x(k), y(v)) : c.moveTo(x(k), y(v)); st = true; }); c.stroke(); };
    line(s.pts.map((p) => (p ? p.mx : null)), "rgba(160,170,185,0.55)", 1);
    line(ctr, "#5aa9ff", 1.5);
    s.pts.forEach((p, k) => { if (fire(p)) { c.fillStyle = "#ff5a3c"; c.fillRect(x(k) - 1.2, y(ctr[k]!) - 1.2, 3, 3); } });
    if (s.iso === curIso()) { c.fillStyle = "#fff"; c.fillRect(x(S.minute / 10) - 0.5, 2, 1.5, H - B - 2); }
    cv.onclick = (e) => { const k = clamp(Math.round(((e.offsetX - L) / (W - L - 4)) * 143), 0, 143); if (s.iso !== curIso()) setDay(doyOf(s.iso)); setMinute(k * 10); };
  }
  const mtgNote = () => `<b>${hhmm(S.minute)} UTC</b> (${hhmm((S.minute + parisOffset(curDate())) % 1440)} à Paris). ${mtgAvail() ? (S.mtgMode === "fire" ? "Rouge vif à jaune : feu actif (3,8 µm) ; vert-bleu : nuages et sol nu." : "Fumées et nuages visibles le jour.") : `<span class="mid">Pas d'image avant le ${MTG_LAYERS[S.mtgMode].from.split("-").reverse().join("/")}.</span>`} La lecture avance de 10 min.`;
  /** change l'heure sans reconstruire le panneau (le curseur reste utilisable pendant le glissement) */
  function setMinute(m: number, fromSlider = false) {
    S.minute = ((Math.round(m / 10) * 10) % 1440 + 1440) % 1440;
    const mr = side.querySelector<HTMLInputElement>("#fr-min"); if (mr && !fromSlider) mr.value = String(S.minute);
    const lab = side.querySelector("#fr-min-lab"); if (lab) lab.innerHTML = mtgNote();
    q("fr-now").innerHTML = `${fmtShort(curDate())} ${S.year}<small>${hhmm(S.minute)} UTC</small>`;
    if (map && ready && S.on.mtg && mtgAvail()) setTiles("mtg", MTG_TILES(S.mtgMode, mtgTime()));
    renderSeries();
  }

  function pushData() {
    if (!map || !ready || !S.data) return;
    (map.getSource("fires") as maplibregl.GeoJSONSource).setData(S.data as unknown as GeoJSON.FeatureCollection);
    (map.getSource("fires-pt") as maplibregl.GeoJSONSource).setData({ type: "FeatureCollection", features: S.data.features.map((f) => ({ type: "Feature", geometry: { type: "Point", coordinates: [f.properties.lon, f.properties.lat] }, properties: f.properties })) });
  }

  const setTiles = (id: string, url: string) => { const s = map?.getSource(id) as unknown as { setTiles?: (t: string[]) => void } | undefined; s?.setTiles?.([url]); };
  function update() {
    q("fr-now").innerHTML = `${fmtShort(curDate())} ${S.year}<small>${S.on.mtg ? `${hhmm(S.minute)} UTC` : new Intl.DateTimeFormat("fr-FR", { weekday: "long", timeZone: "UTC" }).format(curDate())}</small>`;
    q<HTMLSelectElement>("fr-speed").querySelectorAll("option").forEach((o) => (o.textContent = `${o.value} ${S.on.mtg ? "img" : "j"}/s`));
    drawTl(); renderSide(); renderLegend();
    if (!map || !ready) return;
    const iso = curIso(), from = ymd(dayDate(S.year, Math.max(0, S.day - S.hotWindow + 1)));
    setTiles("sat", GIBS_SAT(iso)); setTiles("fwi", EFFIS_FWI(iso)); if (S.on.mtg && mtgAvail()) setTiles("mtg", MTG_TILES(S.mtgMode, mtgTime())); setTiles("hot", GIBS_HOT(S.hotWindow > 1 ? `${from}/${iso}` : iso));
    const age: maplibregl.ExpressionSpecification = ["-", S.day, ["get", "doy"]];
    const color: maplibregl.ExpressionSpecification = ["interpolate", ["linear"], age, ...AGE_STOPS.flatMap(([a, c]) => [a, c])] as unknown as maplibregl.ExpressionSpecification;
    const filt: maplibregl.FilterSpecification = ["<=", ["get", "doy"], S.day];
    for (const l of ["fires-fill", "fires-line", "fires-pt"]) map.setFilter(l, filt);
    map.setPaintProperty("fires-fill", "fill-color", color);
    map.setPaintProperty("fires-pt", "circle-color", color);
    map.setPaintProperty("fires-pt", "circle-opacity", ["interpolate", ["linear"], age, 0, 1, 60, 0.55]);
    const vis = (id: string, on: boolean) => map!.setLayoutProperty(id, "visibility", on ? "visible" : "none");
    baseLayers.forEach((id) => vis(id, !S.on.sat));
    vis("sat", S.on.sat); vis("hot", S.on.hot); vis("fwi", S.on.fwi); vis("mtg", S.on.mtg && mtgAvail()); vis("series-pt", !!S.series); ["fires-fill", "fires-line", "fires-pt"].forEach((l) => vis(l, S.on.fires));
  }

  function setDay(d: number) { S.day = clamp(Math.round(d), 0, S.nDays - 1); update(); }

  // ------------------------------------------------------------------ panneau latéral
  function renderSide() {
    const feats = S.data?.features ?? [], i = S.day;
    const today = feats.filter((f) => f.properties.doy === i), week = feats.filter((f) => f.properties.doy! <= i && f.properties.doy! > i - 7);
    const upto = feats.filter((f) => f.properties.doy! <= i), big = upto.reduce<typeof feats[0] | null>((b, f) => (!b || f.properties.area_ha > b.properties.area_ha ? f : b), null);
    const sum = (a: typeof feats) => a.reduce((s, f) => s + f.properties.area_ha, 0);
    const tg = (k: Layer, label: string, sub: string) => `<label class="toggle"><input type="checkbox" data-l="${k}" ${S.on[k] ? "checked" : ""}><span class="sw"></span><span class="lab">${label}<br><span class="sub">${sub}</span></span></label>`;
    side.innerHTML = `
      <h2>Incendies en France</h2>
      <p class="note" style="margin-top:2px">${fmtLong(curDate())}</p>
      ${S.loading ? `<p class="note"><span class="spin"></span>Chargement des feux EFFIS ${S.year}</p>` : S.err ? `<p class="note bad">${S.err}</p>` : ""}
      <div class="stats" style="margin-top:10px">
        <div class="stat"><div class="l">Ce jour</div><div class="v">${today.length} <small>feux</small></div><div class="s">${n0(sum(today))} ha</div></div>
        <div class="stat"><div class="l">7 derniers jours</div><div class="v">${week.length} <small>feux</small></div><div class="s">${n0(sum(week))} ha</div></div>
        <div class="stat"><div class="l">Depuis le 1er janv.</div><div class="v">${n0(sum(upto))} <small>ha</small></div><div class="s">${upto.length} feux</div></div>
        <div class="stat"><div class="l">Plus grand feu</div><div class="v">${big ? n0(big.properties.area_ha) : "-"} <small>ha</small></div><div class="s">${big ? `${big.properties.commune ?? ""}, ${fmtShort(new Date(big.properties.date))}` : ""}</div></div>
      </div>
      <h3>Feux des 7 derniers jours</h3>
      ${week.length ? `<table>${[...week].sort((a, b) => b.properties.area_ha - a.properties.area_ha).slice(0, 8).map((f) => `<tr class="click" data-id="${f.properties.id}"><td>${f.properties.commune ?? "?"}<br><span style="color:var(--dim);font-size:11px">${f.properties.province ?? ""}</span></td><td class="num">${fmtShort(new Date(f.properties.date))}</td><td class="num"><b>${n0(f.properties.area_ha)}</b> ha</td></tr>`).join("")}</table>` : `<p class="note">Aucun feu cartographié par EFFIS sur cette période.</p>`}
      <h3>Couches</h3>
      ${tg("sat", "Image satellite du jour", "VIIRS NOAA-20, couleurs vraies (fumées, nuages)")}
      ${tg("hot", "Points chauds", "anomalies thermiques VIIRS 375 m, NOAA-20 et 21")}
      <div class="seg" id="fr-hw" style="margin:2px 0 4px 38px"><button data-w="1" class="${S.hotWindow === 1 ? "on" : ""}">jour</button><button data-w="7" class="${S.hotWindow === 7 ? "on" : ""}">7 jours</button></div>
      ${tg("fires", "Surfaces brûlées", "EFFIS, couleur selon l'âge du feu")}
      ${tg("fwi", "Danger météo (FWI)", "EFFIS, modèle Météo-France à 0,1°")}
      ${tg("mtg", "Météosat MTG, toutes les 10 min", "imageur FCI, pixel de 1 à 2 km ; canaux 1,6, 2,2 et 3,8 µm")}
      ${S.on.mtg ? `<div style="margin:2px 0 6px 38px">
        <div class="seg" id="fr-mtgmode" style="margin-bottom:6px">${(Object.keys(MTG_LAYERS) as MtgMode[]).map((k) => `<button data-m="${k}" class="${S.mtgMode === k ? "on" : ""}">${MTG_LAYERS[k].label}</button>`).join("")}</div>
        <div style="display:flex;gap:6px;align-items:center"><button class="btn small icon" id="fr-m-prev" title="-10 min (flèche gauche)">‹</button><input type="range" id="fr-min" min="0" max="1430" step="10" value="${S.minute}" style="flex:1"><button class="btn small icon" id="fr-m-next" title="+10 min (flèche droite)">›</button></div>
        <p class="note" style="margin-top:2px" id="fr-min-lab">${mtgNote()}</p></div>` : ""}
      <h3>Signal Météosat au point</h3><div id="fr-series"></div>
      <h3>Cas d'étude</h3>
      <button class="btn" id="fr-case" style="width:100%">Fontainebleau, 12-15 juillet 2026</button>
      <p class="note">Cliquez la carte pour simuler un départ de feu au point choisi, à la date affichée.</p>
      <h3>Sources</h3>
      <p class="note">Surfaces brûlées : <a href="#" data-url="https://forest-fire.emergency.copernicus.eu/">EFFIS</a> (Copernicus), cartographie MODIS, VIIRS et Sentinel-2 ; les feux de moins de quelques dizaines d'hectares sont souvent absents. Points chauds et image : <a href="#" data-url="https://www.earthdata.nasa.gov/data/tools/gibs">NASA GIBS</a> / FIRMS. Une anomalie thermique n'est pas toujours un feu de végétation (industrie, brûlages). Météosat : <a href="#" data-url="https://view.eumetsat.int/">EUMETSAT, EUMETView</a> (MTG-I1, FCI).</p>`;
    side.querySelectorAll<HTMLInputElement>("input[data-l]").forEach((i2) => (i2.onchange = () => { S.on[i2.dataset.l as Layer] = i2.checked; update(); }));
    side.querySelectorAll<HTMLButtonElement>("#fr-hw button").forEach((b) => (b.onclick = () => { S.hotWindow = Number(b.dataset.w); update(); }));
    side.querySelectorAll<HTMLButtonElement>("#fr-mtgmode button").forEach((b) => (b.onclick = () => { S.mtgMode = b.dataset.m as MtgMode; update(); }));
    const mr = side.querySelector<HTMLInputElement>("#fr-min");
    if (mr) { mr.oninput = () => setMinute(Number(mr.value), true); q("fr-m-prev").onclick = () => step(-1); q("fr-m-next").onclick = () => step(1); }
    renderSeries();
    side.querySelectorAll<HTMLElement>("tr[data-id]").forEach((r) => (r.onclick = () => {
      const f = feats.find((x) => String(x.properties.id) === r.dataset.id); if (!f || !map) return;
      map.flyTo({ center: [f.properties.lon, f.properties.lat], zoom: Math.max(map.getZoom(), 10), duration: 900 });
      popupFire(f.properties, [f.properties.lon, f.properties.lat]);
    }));
    side.querySelectorAll<HTMLAnchorElement>("a[data-url]").forEach((a) => (a.onclick = (e) => { e.preventDefault(); env.openLink(a.dataset.url!); }));
    q("fr-case").onclick = () => env.openCase();
  }

  function renderLegend() {
    const ramp = `linear-gradient(90deg, ${AGE_STOPS.map(([a, c]) => `${c} ${(Math.sqrt(a / 150) * 100).toFixed(0)}%`).join(", ")})`;
    q("fr-legend").innerHTML = `
      ${S.on.fires ? `<div style="color:var(--muted)">Surface brûlée, âge du feu</div><div class="ramp" style="background:${ramp}"></div><div class="ticks"><span>jour même</span><span>10 j</span><span>150 j</span></div>` : ""}
      ${S.on.hot ? `<div class="lg" style="margin-top:6px"><i style="background:#ff2a1a;border-radius:50%"></i>point chaud VIIRS (${S.hotWindow === 1 ? "jour" : "7 jours"})</div>` : ""}
      ${S.on.mtg && S.mtgMode === "fire" ? `<div class="lg" style="margin-top:6px"><i style="background:linear-gradient(90deg,#c0182a,#ff8a00,#ffe600,#fff)"></i>Météosat : feu de plus en plus intense</div>` : ""}
      ${S.on.fwi ? `<div class="lg">${FWI_COLORS.map((c) => `<i style="background:${c};width:18px"></i>`).join("")}</div><div class="ticks"><span>FWI faible</span><span>extrême</span></div>` : ""}`;
    q("fr-legend").hidden = !(S.on.fires || S.on.hot || S.on.fwi || S.on.mtg);
  }

  // ------------------------------------------------------------------ frise annuelle
  const TL = { L: 66, R: 70, T: 14, B: 22 };
  const xOf = (i: number, W: number) => TL.L + ((i + 0.5) / S.nDays) * (W - TL.L - TL.R);
  const iOf = (px: number, W: number) => ((px - TL.L) / (W - TL.L - TL.R)) * S.nDays - 0.5;
  function drawTl() {
    const dpr = window.devicePixelRatio || 1, r = tl.getBoundingClientRect(); if (!r.width) return;
    tl.width = Math.round(r.width * dpr); tl.height = Math.round(r.height * dpr);
    const c = tl.getContext("2d")!; c.setTransform(dpr, 0, 0, dpr, 0, 0);
    const W = r.width, H = r.height, y0 = H - TL.B, ph = y0 - TL.T;
    c.clearRect(0, 0, W, H); c.font = "10.5px Inter, system-ui, sans-serif"; c.textBaseline = "middle";
    const maxHa = Math.max(10, ...S.daily.map((d) => d.ha)), maxCum = Math.max(10, S.cum[S.cum.length - 1] ?? 0);
    const yb = (ha: number) => y0 - Math.sqrt(ha / maxHa) * ph;
    // mois
    c.strokeStyle = "rgba(255,255,255,0.06)"; c.fillStyle = "#8b97a5"; c.textAlign = "left";
    for (let m = 0; m < 12; m++) { const i = (Date.UTC(S.year, m, 1) - Date.UTC(S.year, 0, 1)) / 86400000; if (i >= S.nDays) break; const x = xOf(i, W) - 0.5; c.beginPath(); c.moveTo(x, TL.T); c.lineTo(x, y0); c.stroke(); c.fillText(MONTHS[m], x + 3, H - 9); }
    // échelle (racine carrée) des surfaces quotidiennes
    c.textAlign = "right"; c.fillStyle = "#5f6b78";
    for (const v of [maxHa, maxHa / 4]) { const y = yb(v); c.fillText(`${n0(v)} ha`, TL.L - 6, y); c.beginPath(); c.moveTo(TL.L, y); c.lineTo(W - TL.R, y); c.stroke(); }
    c.fillText("0", TL.L - 6, y0);
    // barres
    const bw = Math.max(1, (W - TL.L - TL.R) / S.nDays - 0.6);
    S.daily.forEach((d, i) => {
      if (!d.ha) return; const age = S.day - i;
      c.fillStyle = i > S.day ? "rgba(255,255,255,0.16)" : age < 1 ? "#ffe08a" : age < 10 ? "#ff8a3d" : "#c4432c";
      c.fillRect(xOf(i, W) - bw / 2, yb(d.ha), bw, y0 - yb(d.ha));
    });
    // cumul
    if (S.cum.length) {
      c.beginPath(); c.strokeStyle = "rgba(90,169,255,0.9)"; c.lineWidth = 1.5;
      S.cum.forEach((v, i) => { const x = xOf(i, W), y = y0 - (v / maxCum) * ph; i ? c.lineTo(x, y) : c.moveTo(x, y); }); c.stroke();
      c.textAlign = "left"; c.fillStyle = "rgba(90,169,255,0.95)"; c.fillText(`${n0(maxCum)} ha`, W - TL.R + 5, TL.T); c.fillText("cumul", W - TL.R + 5, TL.T + 13);
    }
    // Fontainebleau
    if (S.year === 2026) { const x = xOf(doyOf("2026-07-12"), W); c.fillStyle = "#ff6a3d"; c.beginPath(); c.moveTo(x - 4, TL.T - 8); c.lineTo(x + 4, TL.T - 8); c.lineTo(x, TL.T - 2); c.fill(); }
    // curseur
    const cx = xOf(S.day, W); c.strokeStyle = "#fff"; c.lineWidth = 1.4; c.beginPath(); c.moveTo(cx, 2); c.lineTo(cx, y0); c.stroke();
    c.fillStyle = "#e6ebf1"; c.textAlign = "left";
    c.fillText(S.loading ? "chargement…" : "surface brûlée détectée par jour (barres, échelle racine)  ·  cumul annuel (ligne)", TL.L + 4, TL.T - 4);
    if (hover >= 0 && hover < S.nDays) { c.strokeStyle = "rgba(255,255,255,0.35)"; c.beginPath(); c.moveTo(xOf(hover, W), TL.T); c.lineTo(xOf(hover, W), y0); c.stroke(); }
  }
  let drag = false;
  tl.addEventListener("pointerdown", (e) => { drag = true; tl.setPointerCapture(e.pointerId); setDay(iOf(e.offsetX, tl.getBoundingClientRect().width)); });
  tl.addEventListener("pointermove", (e) => {
    const W = tl.getBoundingClientRect().width, i = Math.round(iOf(e.offsetX, W));
    if (drag) setDay(i);
    hover = i >= 0 && i < S.nDays ? i : -1;
    if (hover >= 0) {
      const d = S.daily[hover];
      tip.hidden = false; tip.innerHTML = `<b>${fmtShort(dayDate(S.year, hover))} ${S.year}</b><br>${d?.n ?? 0} feu(x), ${n0(d?.ha ?? 0)} ha<br>cumul : ${n0(S.cum[hover] ?? 0)} ha`;
      tip.style.left = `${Math.min(window.innerWidth - 200, e.clientX + 12)}px`; tip.style.top = `${e.clientY - 70}px`;
    } else tip.hidden = true;
    drawTl();
  });
  tl.addEventListener("pointerup", () => (drag = false));
  tl.addEventListener("pointerleave", () => { hover = -1; tip.hidden = true; drawTl(); });
  new ResizeObserver(() => { drawTl(); map?.resize(); }).observe(tl);

  // ------------------------------------------------------------------ lecture
  let timer = 0;
  /** pas de lecture : 10 min avec Météosat (passage au jour suivant à minuit), sinon 1 jour */
  function step(dir: 1 | -1) {
    if (!S.on.mtg) { setDay(S.day + dir); return; }
    const m = S.minute + 10 * dir;
    if (m >= 1440) { if (S.day < S.nDays - 1) { S.minute = 0; setDay(S.day + 1); } } else if (m < 0) { if (S.day > 0) { S.minute = 1430; setDay(S.day - 1); } } else setMinute(m);
  }
  function play(on = !S.playing) {
    S.playing = on; q("fr-play").textContent = on ? "❚❚" : "▶";
    clearInterval(timer);
    if (on) { if (!S.on.mtg && S.day >= S.nDays - 1) S.day = 0; timer = window.setInterval(() => { if (S.day >= S.nDays - 1 && (!S.on.mtg || S.minute >= 1430)) play(false); else step(1); }, 1000 / S.speed); }
  }
  q("fr-play").onclick = () => play();
  q<HTMLSelectElement>("fr-speed").onchange = (e) => { S.speed = Number((e.target as HTMLSelectElement).value); if (S.playing) play(true); };
  q<HTMLSelectElement>("fr-year").onchange = (e) => { play(false); void loadYear(Number((e.target as HTMLSelectElement).value)); };
  q("fr-today").onclick = () => setDay(S.nDays - 1);
  q("fr-fold").onclick = () => { root.classList.toggle("collapsed"); setTimeout(() => { map?.resize(); drawTl(); }, 30); };
  window.addEventListener("keydown", (e) => {
    if (root.hidden || ["INPUT", "SELECT"].includes((e.target as HTMLElement).tagName)) return;
    if (e.code === "Space") { e.preventDefault(); play(); }
    else if (e.code === "ArrowRight") { if (S.on.mtg && !e.shiftKey) step(1); else setDay(S.day + (S.on.mtg ? 1 : e.shiftKey ? 7 : 1)); }
    else if (e.code === "ArrowLeft") { if (S.on.mtg && !e.shiftKey) step(-1); else setDay(S.day - (S.on.mtg ? 1 : e.shiftKey ? 7 : 1)); }
  });
  window.addEventListener("fw:view", (e) => { if ((e as CustomEvent).detail === "france") { ensureMap(); requestAnimationFrame(() => { map?.resize(); drawTl(); }); } else play(false); });

  void n1;
  renderSide(); renderLegend();
  void loadYear(S.year);
}
