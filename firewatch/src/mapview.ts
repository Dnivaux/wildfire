import maplibregl from "maplibre-gl";
import "maplibre-gl/dist/maplibre-gl.css";
import type { EnsView, FireEvent, Init, SimView } from "./types";
import { U16_NEVER, b64ToBytes, destination, el } from "./util";

export type LayerKey = "relief" | "fuel" | "communes" | "roads" | "cameras" | "events" | "smoke" | "sim" | "prob" | "mtg";
/** Météosat MTG-FCI « température du feu » (EUMETView), une image toutes les 10 min depuis le 5 août 2025 */
const MTG_FROM = Date.UTC(2025, 7, 5);
const MTG_TILES = (iso: string) => "https://view.eumetsat.int/geoserver/wms?service=WMS&version=1.3.0&request=GetMap&styles=&format=image/png&transparent=true"
  + `&layers=mtg_fd:rgb_firetemperature&crs=EPSG:3857&width=256&height=256&bbox={bbox-epsg-3857}&time=${iso}`;
export type Basemap = "dark" | "plan" | "ortho";

const IGN = (layer: string, fmt: string) =>
  `https://data.geopf.fr/wmts?SERVICE=WMTS&REQUEST=GetTile&VERSION=1.0.0&LAYER=${layer}&STYLE=normal&FORMAT=image/${fmt}&TILEMATRIXSET=PM&TILEMATRIX={z}&TILEROW={y}&TILECOL={x}`;

const LAYER_IDS: Record<LayerKey, string[]> = {
  relief: ["relief-layer"], fuel: ["fuel-layer"], communes: ["communes-fill", "communes-line"], roads: ["roads", "roads-a6"],
  cameras: ["cams-fov", "cams"], events: [], smoke: ["smoke-fill", "smoke-line"], sim: ["sim-layer"], prob: ["prob-layer"], mtg: ["mtg-layer"],
};

/** table de couleurs de l'âge de brûlure (minutes) : front vif -> braises sombres */
const AGE_STOPS: [number, [number, number, number, number]][] = [
  [0, [255, 247, 200, 240]], [15, [255, 214, 102, 238]], [60, [255, 160, 50, 228]], [240, [255, 106, 40, 214]],
  [720, [232, 60, 40, 196]], [1800, [150, 35, 40, 176]], [4000, [90, 25, 40, 156]],
];
function buildAgeLut(): Uint8ClampedArray {
  const lut = new Uint8ClampedArray(256 * 4);
  for (let i = 0; i < 256; i++) {
    const age = (i / 4) ** 2;
    let k = 0; while (k < AGE_STOPS.length - 2 && age > AGE_STOPS[k + 1][0]) k++;
    const [a0, c0] = AGE_STOPS[k], [a1, c1] = AGE_STOPS[k + 1];
    const f = Math.min(1, Math.max(0, (age - a0) / (a1 - a0)));
    for (let c = 0; c < 4; c++) lut[i * 4 + c] = c0[c] * (1 - f) + c1[c] * f;
  }
  return lut;
}
const AGE_LUT = buildAgeLut();

const PROB_STOPS: [number, [number, number, number, number]][] = [
  [2, [110, 80, 220, 50]], [20, [150, 70, 200, 110]], [45, [225, 80, 130, 150]], [70, [255, 140, 60, 180]], [100, [255, 225, 110, 215]],
];
function probColor(p: number): [number, number, number, number] {
  if (p < 2) return [0, 0, 0, 0];
  let k = 0; while (k < PROB_STOPS.length - 2 && p > PROB_STOPS[k + 1][0]) k++;
  const [p0, c0] = PROB_STOPS[k], [p1, c1] = PROB_STOPS[k + 1];
  const f = Math.min(1, (p - p0) / (p1 - p0));
  return [0, 1, 2, 3].map((i) => c0[i] * (1 - f) + c1[i] * f) as [number, number, number, number];
}

function makeCanvas(nx: number, ny: number): HTMLCanvasElement {
  const c = document.createElement("canvas"); c.width = nx; c.height = ny; return c;
}

export class MapView {
  map: maplibregl.Map;
  ready: Promise<void>;
  resize() { this.map.resize(); }
  destroy() { this.markers.forEach((m) => m.marker.remove()); this.labels.forEach((l) => l.marker.remove()); this.map.remove(); }
  private canvases: Record<"relief" | "fuel" | "sim" | "prob" | "spectral", HTMLCanvasElement>;
  private vis: Record<LayerKey, boolean> = { relief: true, fuel: false, communes: true, roads: true, cameras: false, events: true, smoke: true, sim: true, prob: false, mtg: false };
  private mtgIso = ""; private mtgWanted = "";
  private markers: { ev: FireEvent; node: HTMLElement; marker: maplibregl.Marker }[] = [];
  private labels: { node: HTMLElement; marker: maplibregl.Marker }[] = [];
  centroids = new Map<number, [number, number]>();
  private simImg: ImageData;
  private probImg: ImageData;
  onCommune: (name: string, id: number, pop: number, lngLat: [number, number]) => void = () => {};
  onEvent: (ev: FireEvent) => void = () => {};

  constructor(container: string, private init: Init) {
    const d = init.domain;
    this.canvases = { relief: makeCanvas(d.nx, d.ny), fuel: makeCanvas(d.nx, d.ny), sim: makeCanvas(d.nx, d.ny), prob: makeCanvas(d.nx, d.ny), spectral: makeCanvas(d.nx, d.ny) };
    this.simImg = new ImageData(d.nx, d.ny); this.probImg = new ImageData(d.nx, d.ny);
    this.map = new maplibregl.Map({
      container,
      style: "https://tiles.openfreemap.org/styles/dark",
      bounds: [[d.lon_min + 0.03, d.lat_min + 0.03], [d.lon_max - 0.02, d.lat_max - 0.04]],
      fitBoundsOptions: { padding: 24 },   // la carte n'est plus recouverte par les panneaux : marge simple
      minZoom: 8.5, maxZoom: 16.5, attributionControl: { compact: true },
    });
    this.map.addControl(new maplibregl.NavigationControl({ showCompass: false }), "top-right");
    this.map.addControl(new maplibregl.ScaleControl({ unit: "metric" }), "bottom-left");
    this.ready = new Promise((res) => this.map.on("load", () => { this.build(); res(); }));
  }

  private coords(): [[number, number], [number, number], [number, number], [number, number]] {
    const d = this.init.domain;
    return [[d.lon_min, d.lat_max], [d.lon_max, d.lat_max], [d.lon_max, d.lat_min], [d.lon_min, d.lat_min]];
  }

  private build() {
    const m = this.map, init = this.init, d = init.domain;
    this.paintStatic();
    // fonds IGN (sans clé) au-dessus du style vectoriel sombre ; masqués par défaut
    m.addSource("plan", { type: "raster", tiles: [IGN("GEOGRAPHICALGRIDSYSTEMS.PLANIGNV2", "png")], tileSize: 256, maxzoom: 18, attribution: "© IGN" });
    m.addSource("ortho", { type: "raster", tiles: [IGN("ORTHOIMAGERY.ORTHOPHOTOS", "jpeg")], tileSize: 256, maxzoom: 19, attribution: "© IGN" });
    m.addLayer({ id: "base-plan", type: "raster", source: "plan", layout: { visibility: "none" } });
    m.addLayer({ id: "base-ortho", type: "raster", source: "ortho", layout: { visibility: "none" } });
    const canvasSrc = (id: string, canvas: HTMLCanvasElement, animate: boolean) => m.addSource(id, { type: "canvas", canvas, coordinates: this.coords(), animate } as never);
    canvasSrc("relief", this.canvases.relief, false);
    canvasSrc("fuel", this.canvases.fuel, false);
    canvasSrc("spectral", this.canvases.spectral, false);
    canvasSrc("prob", this.canvases.prob, true);
    canvasSrc("sim", this.canvases.sim, true);
    const rl = (id: string, src: string, opacity: number, vis: boolean, resampling: "linear" | "nearest" = "linear") =>
      m.addLayer({ id, type: "raster", source: src, paint: { "raster-opacity": opacity, "raster-fade-duration": 0, "raster-resampling": resampling }, layout: { visibility: vis ? "visible" : "none" } });
    rl("relief-layer", "relief", 1, this.vis.relief);
    rl("fuel-layer", "fuel", 0.78, this.vis.fuel, "nearest");
    rl("spectral-layer", "spectral", 0.92, true, "nearest");
    m.addSource("mtg", { type: "raster", tiles: [MTG_TILES("2026-07-12T16:00:00Z")], tileSize: 256, maxzoom: 8, attribution: "EUMETSAT / MTG-FCI (EUMETView)" });
    m.addLayer({ id: "mtg-layer", type: "raster", source: "mtg", paint: { "raster-opacity": 0.8, "raster-fade-duration": 0 }, layout: { visibility: this.vis.mtg ? "visible" : "none" } });
    rl("prob-layer", "prob", 0.95, this.vis.prob);
    rl("sim-layer", "sim", 0.96, this.vis.sim);

    m.addSource("communes", { type: "geojson", data: init.communes, promoteId: "id" });
    m.addLayer({ id: "communes-fill", type: "fill", source: "communes", paint: {
      "fill-color": ["interpolate", ["linear"], ["coalesce", ["feature-state", "p"], 0], 0, "rgba(255,106,61,0)", 1, "rgba(255,106,61,0.34)"],
      "fill-outline-color": "rgba(0,0,0,0)" } });
    m.addLayer({ id: "communes-line", type: "line", source: "communes", paint: { "line-color": "rgba(255,255,255,0.20)", "line-width": ["interpolate", ["linear"], ["zoom"], 9, 0.5, 13, 1.2], "line-dasharray": [2, 2] } });
    m.addSource("roads", { type: "geojson", data: init.roads });
    m.addLayer({ id: "roads", type: "line", source: "roads", filter: ["!=", ["get", "num"], "A6"], paint: { "line-color": "rgba(170,185,205,0.45)", "line-width": ["interpolate", ["linear"], ["zoom"], 9, 0.5, 14, 2.2] } });
    m.addLayer({ id: "roads-a6", type: "line", source: "roads", filter: ["==", ["get", "num"], "A6"], paint: { "line-color": "rgba(255,255,255,0.92)", "line-width": ["interpolate", ["linear"], ["zoom"], 9, 1.4, 14, 4.5] } });

    const cams = init.cameras;
    m.addSource("cams", { type: "geojson", data: { type: "FeatureCollection", features: cams.map((c) => ({ type: "Feature", geometry: { type: "Point", coordinates: [c.lon, c.lat] },
      properties: { id: c.id, dir: c.direction ?? -1, s: c.surveillance ?? "", k: c.kind ?? "", mount: c.mount ?? "" } })) } });
    const fov = cams.filter((c) => c.direction != null).map((c) => {
      const pts: [number, number][] = [[c.lon, c.lat]];
      for (let a = -25; a <= 25; a += 5) pts.push(destination(c.lon, c.lat, (c.direction as number) + a, 0.9));
      pts.push([c.lon, c.lat]);
      return { type: "Feature" as const, geometry: { type: "Polygon" as const, coordinates: [pts] }, properties: {} };
    });
    m.addSource("cams-fov", { type: "geojson", data: { type: "FeatureCollection", features: fov } });
    m.addLayer({ id: "cams-fov", type: "fill", source: "cams-fov", paint: { "fill-color": "rgba(53,208,186,0.14)", "fill-outline-color": "rgba(53,208,186,0.4)" } });
    m.addLayer({ id: "cams", type: "circle", source: "cams", paint: {
      "circle-radius": ["interpolate", ["linear"], ["zoom"], 9, 2.2, 14, 5.5],
      "circle-color": ["case", [">=", ["get", "dir"], 0], "#35d0ba", "#7f8fa3"], "circle-stroke-color": "rgba(0,0,0,0.7)", "circle-stroke-width": 1, "circle-opacity": 0.9 } });

    m.addSource("smoke", { type: "geojson", data: { type: "FeatureCollection", features: [] } });
    m.addLayer({ id: "smoke-fill", type: "fill", source: "smoke", paint: { "fill-color": "rgba(214,220,230,0.08)" } });
    m.addLayer({ id: "smoke-line", type: "line", source: "smoke", paint: { "line-color": "rgba(230,236,245,0.35)", "line-width": 1, "line-dasharray": [3, 2] } });

    m.addSource("rays", { type: "geojson", data: { type: "FeatureCollection", features: [] } });
    m.addLayer({ id: "rays-fov", type: "fill", source: "rays", filter: ["==", ["get", "k"], "fov"], paint: { "fill-color": "rgba(90,169,255,0.13)", "fill-outline-color": "rgba(90,169,255,0.5)" } });
    m.addLayer({ id: "rays-line", type: "line", source: "rays", filter: ["==", ["get", "k"], "ray"], paint: { "line-color": ["get", "c"], "line-width": 2.6, "line-dasharray": [2, 1] } });
    m.addLayer({ id: "rays-cam", type: "circle", source: "rays", filter: ["==", ["get", "k"], "cam"], paint: { "circle-radius": 6, "circle-color": "#fff", "circle-stroke-color": "#5aa9ff", "circle-stroke-width": 3 } });
    for (const [id, layers] of Object.entries(LAYER_IDS)) if (!this.vis[id as LayerKey]) layers.forEach((l) => m.setLayoutProperty(l, "visibility", "none"));

    m.on("click", "communes-fill", (e) => {
      const f = e.features?.[0]; if (!f) return;
      this.onCommune(String(f.properties?.name), Number(f.properties?.id), Number(f.properties?.population), [e.lngLat.lng, e.lngLat.lat]);
    });
    m.on("click", "cams", (e) => {
      const f = e.features?.[0]; if (!f) return;
      const p = f.properties as Record<string, string | number>;
      new maplibregl.Popup({ closeButton: false, offset: 8 }).setLngLat(e.lngLat).setHTML(
        `<b>Caméra OSM #${p.id}</b><br>surveillance : ${p.s || "non renseigné"}<br>type : ${p.k || "?"}<br>fixation : ${p.mount || "?"}<br>azimut : ${Number(p.dir) >= 0 ? p.dir + "°" : "non renseigné"}`).addTo(m);
    });
    m.on("mouseenter", "cams", () => (m.getCanvas().style.cursor = "pointer"));
    m.on("mouseleave", "cams", () => (m.getCanvas().style.cursor = ""));
    m.on("mouseenter", "communes-fill", () => (m.getCanvas().style.cursor = "pointer"));
    m.on("mouseleave", "communes-fill", () => (m.getCanvas().style.cursor = ""));

    // marqueurs de foyers et étiquettes de communes (HTML : pas besoin de polices vectorielles)
    for (const ev of init.events) {
      if (ev.lon == null || ev.lat == null) continue;
      const node = el("div", `fire-marker ${ev.kind}`);
      node.title = ev.label;
      node.addEventListener("click", (e) => { e.stopPropagation(); this.onEvent(ev); });
      this.markers.push({ ev, node, marker: new maplibregl.Marker({ element: node }).setLngLat([ev.lon, ev.lat]).addTo(m) });
    }
    for (const f of init.communes.features) this.centroids.set(Number(f.properties?.id), centroid(f.geometry));
    const evac = new Set(init.evacuated);
    const feats = init.communes.features.map((f) => ({ f, c: centroid(f.geometry), pop: Number(f.properties?.population ?? 0), name: String(f.properties?.name) }))
      .filter((x) => x.c[0] > d.lon_min && x.c[0] < d.lon_max && x.c[1] > d.lat_min && x.c[1] < d.lat_max)
      .sort((a, b) => b.pop - a.pop);
    const keep = new Set<string>(["Fontainebleau", "Noisy-sur-École"]); evac.forEach((n) => keep.add(n));   // les autres noms viennent du fond de carte
    for (const x of feats) {
      if (!keep.has(x.name)) continue;
      const node = el("div", "commune-label" + (evac.has(x.name) ? " evac" : ""), x.name);
      this.labels.push({ node, marker: new maplibregl.Marker({ element: node, anchor: "center" }).setLngLat(x.c).addTo(m) });
    }
  }

  private paintStatic() {
    const d = this.init.domain, n = d.nx * d.ny;
    if (this.init.hillshade) {
      const v = b64ToBytes(this.init.hillshade.b64), ctx = this.canvases.relief.getContext("2d")!, img = ctx.createImageData(d.nx, d.ny);
      for (let i = 0; i < n; i++) {
        const s = v[i];
        if (s < 205) { img.data[i * 4 + 3] = Math.min(200, (205 - s) * 1.15); } else { img.data[i * 4] = img.data[i * 4 + 1] = img.data[i * 4 + 2] = 255; img.data[i * 4 + 3] = (s - 205) * 1.1; }
      }
      ctx.putImageData(img, 0, 0);
    }
    const f = b64ToBytes(this.init.fuel.b64), fctx = this.canvases.fuel.getContext("2d")!, fimg = fctx.createImageData(d.nx, d.ny);
    for (let i = 0; i < n; i++) {
      const col = this.init.fuel_colors[f[i]] ?? [128, 128, 128];
      fimg.data[i * 4] = col[0]; fimg.data[i * 4 + 1] = col[1]; fimg.data[i * 4 + 2] = col[2]; fimg.data[i * 4 + 3] = f[i] === 0 ? 150 : 210;
    }
    fctx.putImageData(fimg, 0, 0);
  }

  setBasemap(b: Basemap) {
    for (const k of ["plan", "ortho"] as const) this.map.setLayoutProperty(`base-${k}`, "visibility", k === b ? "visible" : "none");
  }

  /** image Météosat de l'instant affiché (arrondi aux 10 min) ; les tuiles ne sont rechargées que si la couche est visible */
  setMtgTime(d: Date) {
    const ms = Math.floor(d.getTime() / 600000) * 600000;
    this.mtgWanted = ms >= MTG_FROM ? new Date(ms).toISOString().slice(0, 16) + ":00Z" : "";
    this.applyMtg();
  }
  private applyMtg() {
    if (!this.vis.mtg || !this.mtgWanted || this.mtgWanted === this.mtgIso) return;
    const src = this.map.getSource("mtg") as unknown as { setTiles?: (t: string[]) => void } | undefined;
    if (src?.setTiles) { src.setTiles([MTG_TILES(this.mtgWanted)]); this.mtgIso = this.mtgWanted; }
  }

  setVisible(key: LayerKey, on: boolean) {
    this.vis[key] = on;
    if (key === "mtg") this.applyMtg();
    LAYER_IDS[key].forEach((l) => this.map.setLayoutProperty(l, "visibility", on ? "visible" : "none"));
    if (key === "events") this.markers.forEach((m) => (m.node.style.display = on ? "" : "none"));
    if (key === "communes") this.labels.forEach((l) => (l.node.style.display = on ? "" : "none"));
  }

  /** peint la progression du feu simulé à l'instant t (minutes) */
  paintSim(sim: SimView | null, t: number) {
    const cv = this.canvases.sim;
    if (sim && (cv.width !== sim.nx || cv.height !== sim.ny)) { cv.width = sim.nx; cv.height = sim.ny; this.simImg = new ImageData(sim.nx, sim.ny); }
    const ctx = cv.getContext("2d")!, data = this.simImg.data;
    if (!sim) { data.fill(0); ctx.putImageData(this.simImg, 0, 0); return; }
    const a = sim.arrival, n = a.length;
    for (let i = 0; i < n; i++) {
      const v = a[i], o = i * 4;
      if (v === U16_NEVER || v > t) { data[o + 3] = 0; continue; }
      const idx = Math.min(255, Math.floor(Math.sqrt(t - v) * 4)) * 4;
      data[o] = AGE_LUT[idx]; data[o + 1] = AGE_LUT[idx + 1]; data[o + 2] = AGE_LUT[idx + 2]; data[o + 3] = AGE_LUT[idx + 3];
    }
    ctx.putImageData(this.simImg, 0, 0);
  }

  /** peint la probabilité de brûlure de l'ensemble (couche la plus proche de t) */
  paintProb(ens: EnsView | null, t: number): number | null {
    const cv = this.canvases.prob;
    if (ens && (cv.width !== ens.nx || cv.height !== ens.ny)) { cv.width = ens.nx; cv.height = ens.ny; this.probImg = new ImageData(ens.nx, ens.ny); }
    const ctx = cv.getContext("2d")!, data = this.probImg.data;
    if (!ens) { data.fill(0); ctx.putImageData(this.probImg, 0, 0); return null; }
    let best = 0; ens.layerMin.forEach((m, i) => { if (Math.abs(m - t) < Math.abs(ens.layerMin[best] - t)) best = i; });
    const layer = ens.layers[best], n = layer.length;
    const lut = Array.from({ length: 101 }, (_, p) => probColor(p));
    for (let i = 0; i < n; i++) { const c = lut[layer[i]], o = i * 4; data[o] = c[0]; data[o + 1] = c[1]; data[o + 2] = c[2]; data[o + 3] = c[3]; }
    ctx.putImageData(this.probImg, 0, 0);
    return ens.layerMin[best];
  }

  /** peint une grille RGBA (couche spectrale Sentinel-2) ; `null` l'efface. Calque statique : on force un envoi de texture. */
  paintSpectral(nx: number, ny: number, rgba: Uint8ClampedArray | null) {
    const cv = this.canvases.spectral;
    if (cv.width !== nx || cv.height !== ny) { cv.width = nx; cv.height = ny; }
    const ctx = cv.getContext("2d")!;
    if (rgba) ctx.putImageData(new ImageData(rgba as Uint8ClampedArray<ArrayBuffer>, nx, ny), 0, 0); else ctx.clearRect(0, 0, nx, ny);
    const src = this.map.getSource("spectral") as unknown as { play(): void; pause(): void } | undefined;
    if (src) { src.play(); requestAnimationFrame(() => requestAnimationFrame(() => src.pause())); }
  }

  /** peint une couche de probabilité fournie telle quelle (prévision 1 / 3 / 6 h) */
  paintProbBytes(nx: number, ny: number, layer: Uint8Array | null) {
    const cv = this.canvases.prob;
    if (layer && (cv.width !== nx || cv.height !== ny)) { cv.width = nx; cv.height = ny; this.probImg = new ImageData(nx, ny); }
    const ctx = cv.getContext("2d")!, data = this.probImg.data;
    if (!layer) { data.fill(0); ctx.putImageData(this.probImg, 0, 0); return; }
    const lut = Array.from({ length: 101 }, (_, p) => probColor(p));
    for (let i = 0; i < layer.length; i++) { const c = lut[layer[i]], o = i * 4; data[o] = c[0]; data[o + 1] = c[1]; data[o + 2] = c[2]; data[o + 3] = c[3]; }
    ctx.putImageData(this.probImg, 0, 0);
  }

  /** met à jour l'état des marqueurs de foyers */
  setEventsTime(t: number, fixMin: number) {
    for (const { ev, node } of this.markers) {
      const started = t >= ev.t_min;
      node.classList.toggle("future", !started);
      node.classList.toggle("active", started && t < Math.min(ev.t_min + 12 * 60, fixMin) && ev.kind !== "earlier");
      node.classList.toggle("past", started && !node.classList.contains("active"));
    }
  }

  /** cônes de fumée : direction opposée au vent (d'où il vient), longueur = 3 h de transport plafonnée à 25 km */
  setSmoke(cones: { lon: number; lat: number; windFrom: number; speed: number }[]) {
    const feats = cones.map((c) => {
      const to = (c.windFrom + 180) % 360, len = Math.min(25, c.speed * 10.8), pts: [number, number][] = [[c.lon, c.lat]];
      for (let a = -22.5; a <= 22.5; a += 5.625) pts.push(destination(c.lon, c.lat, to + a, len));
      pts.push([c.lon, c.lat]);
      return { type: "Feature" as const, geometry: { type: "Polygon" as const, coordinates: [pts] }, properties: {} };
    });
    (this.map.getSource("smoke") as maplibregl.GeoJSONSource | undefined)?.setData({ type: "FeatureCollection", features: feats });
  }

  /** caméra, champ de vision et rayons de visée issus des détections */
  setRays(fc: GeoJSON.FeatureCollection) { (this.map.getSource("rays") as maplibregl.GeoJSONSource | undefined)?.setData(fc); }

  /** colore les communes selon la probabilité d'être atteintes (0-1) */
  setExposure(p: Map<number, number>, prev: Iterable<number>) {
    for (const id of prev) this.map.removeFeatureState({ source: "communes", id });
    for (const [id, v] of p) this.map.setFeatureState({ source: "communes", id }, { p: v });
  }

  flyTo(lon: number, lat: number, zoom = 11.5) {
    this.map.flyTo({ center: [lon, lat], zoom, duration: 900 });
  }
}

function centroid(g: GeoJSON.Geometry): [number, number] {
  let ring: number[][] = [];
  if (g.type === "Polygon") ring = g.coordinates[0];
  else if (g.type === "MultiPolygon") ring = g.coordinates.map((p) => p[0]).sort((a, b) => b.length - a.length)[0];
  let x = 0, y = 0; for (const p of ring) { x += p[0]; y += p[1]; }
  return ring.length ? [x / ring.length, y / ring.length] : [0, 0];
}
