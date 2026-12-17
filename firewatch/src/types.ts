export interface Domain { lon_min: number; lon_max: number; lat_min: number; lat_max: number; cell_m: number; nx: number; ny: number }
export interface FireEvent {
  id: string; kind: "earlier" | "main" | "secondary" | "resume" | "info"; t_min: number; local: string; uncertain_time: boolean;
  lon: number | null; lat: number | null; label: string; note: string; area_ha: number | null;
}
export interface Reference { id: string; role: "calage-1" | "calage-2" | "validation"; label: string; t_min: number; area_ha: number; note: string }
export interface Weather { temp: number[]; rh: number[]; wind_ms: number[]; wind_dir: number[]; precip: number[]; ffmc: number[]; isi: number[]; bui: number[]; fwi: number[]; angstrom: number[] }
export interface DailyRow { date: string; temp: number; rh: number; wind_kmh: number; rain24: number; ffmc: number; dmc: number; dc: number; isi: number; bui: number; fwi: number; class: number }
export interface Raster8 { nx: number; ny: number; b64: string }
export interface Camera { id: number; lon: number; lat: number; surveillance: string | null; kind: string | null; mount: string | null; direction: number | null }
export interface Params { k: number; wind_bias_deg: number; wind_scale: number; lb_max: number; supp_from_min: number; supp_factor: number; fix_min: number }
export interface Calibration { value: number; area_ha: number; target_ha: number; iterations: number; saturated: boolean }
export interface CheckPoint { id: string; role: string; label: string; t_min: number; target_ha: number; sim_ha: number; free_ha: number }
export interface RegionInfo { id: string; name: string; kind: "case" | "free"; calibrated: boolean; ignition: [number, number]; weather_note: string }
export interface Init {
  region: RegionInfo;
  domain: Domain; origin_utc: string; hours: number; utc_offset_h: number;
  events: FireEvent[]; references: Reference[]; evacuated: string[]; sources: [string, string][];
  weather: Weather; daily: DailyRow[]; grid_point: [number, number];
  fuel: Raster8; fuel_names: string[]; fuel_colors: [number, number, number][]; hillshade: Raster8 | null;
  roads: GeoJSON.FeatureCollection; communes: GeoJSON.FeatureCollection; cameras: Camera[];
  class_thresholds: number[]; class_names: string[];
  default_params: Params; calibration: { k: Calibration; supp: Calibration }; checks: CheckPoint[]; data_cards: DataCard[];
}
export interface IgnReq { lon: number; lat: number; t_min: number }
export interface EnsConfig { n: number; seed: number; sigma_pos_m: number; sigma_dir_deg: number; sigma_wind: number; sigma_k: number; sigma_t_min: number; sigma_supp: number }
export interface SimRequest {
  cell_m?: number; ignitions: IgnReq[]; k?: number; wind_bias_deg?: number; wind_scale?: number; lb_max?: number;
  supp_from_min?: number; supp_factor?: number; fix_min?: number; free?: boolean; t_end_h?: number; ens?: Partial<EnsConfig>;
}
export interface CommuneEta { id: number; name: string; population: number; eta_min: number; evacuated: boolean }
export interface SimResponse { nx: number; ny: number; cell_m: number; arrival_b64: string; area_h: number[]; communes: CommuneEta[]; params: Params; burned_ha: number; elapsed_ms: number }
export interface CommuneProb { id: number; name: string; population: number; p_touch: number; eta: [number, number, number]; evacuated: boolean }
export interface EnsResponse { nx: number; ny: number; n: number; layer_min: number[]; layers_b64: string[]; area_q: [number, number, number][]; communes: CommuneProb[]; elapsed_ms: number }
export interface CalibResponse { calibration: { k: Calibration; supp: Calibration }; checks: CheckPoint[]; params: Params; elapsed_ms: number }

/** Simulation décodée côté interface */
export interface SimView { nx: number; ny: number; arrival: Uint16Array; resp: SimResponse }
export interface EnsView { nx: number; ny: number; layerMin: number[]; layers: Uint8Array[]; resp: EnsResponse }

export interface DetectorStatus { loaded: boolean; name: string; input: [number, number]; classes: string[]; searched: string[]; card?: { metrics_val?: { precision: number; recall: number; map50: number; map50_95: number }; dataset?: { train_images: number; val_images: number }; warning?: string | null } | null }
export interface Det { x1: number; y1: number; x2: number; y2: number; score: number; class_id: number; name: string }
export interface Detections { width: number; height: number; detections: Det[]; elapsed_ms: number; model_input: [number, number] }

export interface DataCard { id: string; name: string; provider: string; license: string; time_coverage: string; acquisition: string; crs: string; resolution: string; variables: string; limitations: string; url: string }
export interface ObsSeed { lon: number; lat: number; az_deg: number; d_min_km: number; d_max_km: number; t_min: number }
export interface ForecastRequest { sim: SimRequest; t_min: number; horizons_h?: number[]; obs?: ObsSeed }
export interface ForecastResponse {
  nx: number; ny: number; n: number; source: "sim" | "obs"; t0_min: number; inside_domain: boolean;
  horizons_h: number[]; layer_min: number[]; layers_b64: string[]; new_area_q: [number, number, number][]; observed_ha: number;
  communes: CommuneProb[]; elapsed_ms: number;
}
export interface Settings { server_url: string; token: string; python: string }
export interface ServerHealth { ok: boolean; service: string; version: string; backend: string; cuda: boolean; gpu: string | null; auth: boolean; models: Record<string, unknown> }
export interface SegObject { prompt: string; obj_id: number; score: number; box: number[]; area_frac: number; mask_png_b64: string }
export interface SegImageResp { width: number; height: number; results: { prompt: string; objects: SegObject[] }[]; model: string; elapsed_ms: number }
export interface SegVideoResult { width: number; height: number; prompts: string[]; model: string; frames: { index: number; t: number; objects: SegObject[] }[] }
export interface VideoJob { status: "running" | "done" | "error"; progress: number; frames: number; error?: string; result?: SegVideoResult }

export interface SpectralScore { obs_ha: number; sim_ha: number; tp: number; fp: number; fneg: number; precision: number; recall: number; iou: number; dice: number; auc: number; brier: number; forest_valid_cells: number }
export interface SpectralPayload {
  meta: { pre: { scene: string; datetime: string; cloud_cover: number }; mid: { scene: string; datetime: string; cloud_cover: number; valid_fraction: number }; post: { scene: string; datetime: string; cloud_cover: number; valid_fraction: number }; ranges: Record<string, [number, number]>; provider: string; limits: string };
  validation: { t_mid_min: number; t_post_min: number; mid: SpectralScore; post: SpectralScore; n_members: number; threshold: number };
  ndvi: Raster8; ndmi: Raster8; dnbr_mid: Raster8; dnbr_post: Raster8; burnt_mid: Raster8; burnt_post: Raster8; agree_mid: Raster8; agree_post: Raster8;
}

export interface NationalPayload {
  grid: { lon_min: number; lon_max: number; lat_min: number; lat_max: number; nx: number; ny: number };
  days: string[]; today_idx: number; center_idx: number; season_first: string; season_last: string; fwi_b64: string[]; class_share: number[][]; max_fwi: number[];
  departements: GeoJSON.FeatureCollection; nodes: number; res_deg: number; updated_utc: string; partial: string | null; note: string;
}
export interface CellSeries { node_lon: number; node_lat: number; dist_km: number; days: string[]; rows: DailyRow[] }

export interface EffisProps { id: number; date: string; time: string; area_ha: number; commune: string | null; province: string | null; lon: number; lat: number; forest_pct: number; shrub_pct: number; agri_pct: number; natura2000_pct: number; doy?: number }
export interface EffisCollection { type: "FeatureCollection"; year: number; count: number; features: GeoJSON.Feature<GeoJSON.Geometry, EffisProps>[]; source: string; fetched_utc: string }

/** Forêt et végétation dans l'image (serveur : segmentation de scène ADE20K) */
export interface VegFrame { index: number; t: number; fractions: { tree: number; grass: number; plant: number; field: number; vegetation: number }; confidence: number; top_classes: { name: string; frac: number }[]; mask_png_b64: string }
export interface VegResp { width: number; height: number; model: string; frames: VegFrame[]; elapsed_ms: number }
/** Structure de la végétation avant le feu (python/vegetation_lidar.py) */
export interface LidarCompare { burnt_median: number; unburnt_median: number; effect_auc: number; n_burnt: number; n_unburnt: number }
export interface LidarTile { tile: string; acquisition: string; points: number; cell_m: number; source: string; tile_means: Record<string, number>; burnt_vs_unburnt?: Record<string, LidarCompare>; burnt_fraction?: number; figure_png_b64?: string }
