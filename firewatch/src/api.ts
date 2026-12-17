import type { LidarTile, EffisCollection, CalibResponse, DetectorStatus, Detections, EnsResponse, ForecastRequest, ForecastResponse, CellSeries, Init, NationalPayload, Settings, SimRequest, SimResponse, SpectralPayload } from "./types";

const inTauri = typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;

async function mock<T>(name: string): Promise<T> {
  const r = await fetch(`/mock/${name}.json`);
  if (!r.ok || !(r.headers.get("content-type") ?? "").includes("json")) throw new Error(`mode navigateur : « ${name} » n'est disponible que dans l'application de bureau`);
  return r.json();
}

export async function init(onProgress: (pct: number, msg: string) => void): Promise<Init> {
  if (!inTauri) { onProgress(60, "Mode navigateur : maquettes locales"); return mock<Init>("init"); }
  const { invoke } = await import("@tauri-apps/api/core");
  const { listen } = await import("@tauri-apps/api/event");
  const un = await listen<{ pct: number; msg: string }>("init-progress", (e) => onProgress(e.payload.pct, e.payload.msg));
  try { return await invoke<Init>("init"); } finally { un(); }
}

async function call<T>(cmd: string, req: SimRequest, mockName: string): Promise<T> {
  if (!inTauri) return mock<T>(mockName);
  const { invoke } = await import("@tauri-apps/api/core");
  return invoke<T>(cmd, { req });
}
export const simulate = (req: SimRequest) => call<SimResponse>("simulate", req, req.free ? "simfree" : "sim");
export const ensemble = (req: SimRequest) => call<EnsResponse>("ensemble", req, "ens");
export const calibrate = (req: SimRequest) => call<CalibResponse>("calibrate", req, "calib");
export const isDesktop = inTauri;

async function invokeOr<T>(cmd: string, args: Record<string, unknown>, mockName: string): Promise<T> {
  if (!inTauri) return mock<T>(mockName);
  const { invoke } = await import("@tauri-apps/api/core");
  return invoke<T>(cmd, args);
}
export const detectorStatus = () => invokeOr<DetectorStatus>("detector_status", {}, "detector");
export const importModel = (name: string, dataB64: string) => invokeOr<DetectorStatus>("import_model", { name, dataB64 }, "detector");
export const detect = (imageB64: string, conf: number, iou: number) => invokeOr<Detections>("detect", { imageB64, conf, iou }, "detect");
export const spectral = (threshold: number) => invokeOr<SpectralPayload>("spectral", { threshold }, "spectral");
export const forecast = (req: ForecastRequest) => invokeOr<ForecastResponse>("forecast", { req }, "forecast");

export async function getSettings(): Promise<Settings> {
  if (inTauri) { const { invoke } = await import("@tauri-apps/api/core"); return invoke<Settings>("get_settings"); }
  try { return { server_url: "http://127.0.0.1:8765", token: "", python: "", ...JSON.parse(localStorage.getItem("fw-settings") ?? "{}") }; } catch { return { server_url: "http://127.0.0.1:8765", token: "", python: "" }; }
}
export async function saveSettings(s: Settings): Promise<void> {
  if (inTauri) { const { invoke } = await import("@tauri-apps/api/core"); await invoke("save_settings", { settings: s }); } else localStorage.setItem("fw-settings", JSON.stringify(s));
}

/** Appel du serveur d'inférence : via Rust dans l'application, directement (CORS) dans le navigateur de développement. */
export async function remote<T>(method: "GET" | "POST", s: Settings, path: string, body?: unknown): Promise<T> {
  if (inTauri) {
    const { invoke } = await import("@tauri-apps/api/core");
    return invoke<T>("remote_call", { method, url: s.server_url, token: s.token, path, body: body ?? null });
  }
  const r = await fetch(s.server_url.replace(/\/$/, "") + path, { method, headers: { "Content-Type": "application/json", ...(s.token ? { Authorization: `Bearer ${s.token}` } : {}) }, body: body ? JSON.stringify(body) : undefined });
  const txt = await r.text();
  if (!r.ok) throw new Error(`le serveur répond ${r.status} : ${(() => { try { return JSON.parse(txt).detail; } catch { return txt.slice(0, 160); } })()}`);
  return JSON.parse(txt);
}

/** Écrit un fichier dans Téléchargements (application) ou le télécharge (navigateur). Renvoie le chemin ou le nom. */
export async function exportFile(name: string, content: string, mime = "application/json"): Promise<string> {
  if (inTauri) { const { invoke } = await import("@tauri-apps/api/core"); return invoke<string>("export_file", { name, content }); }
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([content], { type: mime })); a.download = name; a.click(); return name;
}

/** Zone libre : 40 km autour d'un point, départ de feu à `tUtc` (« AAAA-MM-JJTHH:00 », UTC) ou maintenant si vide. Non calibrée. */
export async function regionInit(lon: number, lat: number, tUtc: string, onProgress: (pct: number, msg: string) => void): Promise<Init> {
  if (!inTauri) { onProgress(80, "Mode navigateur : maquette locale"); return mock<Init>("region"); }
  const { invoke } = await import("@tauri-apps/api/core");
  const { listen } = await import("@tauri-apps/api/event");
  const un = await listen<{ pct: number; msg: string }>("init-progress", (e) => onProgress(e.payload.pct, e.payload.msg));
  try { return await invoke<Init>("region_init", { lon, lat, tUtc: tUtc || null }); } finally { un(); }
}

/** Carte nationale du danger. Le premier appel télécharge l'archive ERA5 par lots (quelques minutes à 1°), les suivants sont rapides. */
export async function nationalLoad(resDeg: number, force: boolean, onProgress: (pct: number, msg: string) => void): Promise<NationalPayload> {
  if (!inTauri) { onProgress(100, "Mode navigateur : maquette locale"); return mock<NationalPayload>("national"); }
  const { invoke } = await import("@tauri-apps/api/core");
  const { listen } = await import("@tauri-apps/api/event");
  const un = await listen<{ pct: number; msg: string }>("national-progress", (e) => onProgress(e.payload.pct, e.payload.msg));
  try { return await invoke<NationalPayload>("national_load", { resDeg, force }); } finally { un(); }
}
/** Les 14 jours autour d'une date « AAAA-MM-JJ » (toute la saison en cache, jusqu'aux prévisions). */
export async function nationalPayload(center: string): Promise<NationalPayload> {
  if (!inTauri) return mock<NationalPayload>("national");
  const { invoke } = await import("@tauri-apps/api/core");
  return invoke<NationalPayload>("national_payload", { center });
}
/** Feux cartographiés par EFFIS en France pour une année (GeoJSON, une entité par feu). */
export const vegetationLidar = () => invokeOr<{ tiles: LidarTile[] }>("vegetation_lidar", {}, "vegetation_lidar");
export const effisFires = (year: number) => invokeOr<EffisCollection>("effis_fires", { year }, `effis_${year}`);

export async function nationalCell(lon: number, lat: number, center: string): Promise<CellSeries> {
  if (!inTauri) return mock<CellSeries>("cell");
  const { invoke } = await import("@tauri-apps/api/core");
  return invoke<CellSeries>("national_cell", { lon, lat, center });
}
