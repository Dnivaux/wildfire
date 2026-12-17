/**
 * Analyse spectrale RGB d'une vidéo classique (même algorithme que python/eval_spectral.py).
 *
 * Une vidéo ordinaire n'a que trois bandes larges du visible (rouge, vert, bleu) : ni proche infrarouge, ni thermique.
 * On en tire :
 *  - la couleur de chaque pixel : flamme (rouge-orangé, saturé, lumineux), végétation verte (indice ExG), gris peu saturé ;
 *  - son spectre temporel : transformée de Fourier de la luminance sur 2,4 s d'images consécutives. Une flamme scintille
 *    entre 1,5 et 12 Hz (Töreyin et al., 2006) ; un objet rouge immobile ou un feu de voiture régulier, beaucoup moins.
 * Hypothèses : caméra fixe, au moins 10 images/s.
 */

export interface SpecWindow {
  t: number; t0: number; t1: number; n: number; fps: number; w: number; h: number;
  /** parts de l'image : couleur et scintillement réunis, scintillement seul, couleur flamme seule */
  flame: number; flicker: number; color: number;
  /** végétation verte (ExG > 0,05) et zones grises peu saturées (fumée possible, ciel, béton) sur l'image moyenne */
  veg: number; gray: number;
  /** fréquence où les pixels flamme ont le plus d'énergie (Hz) */
  peakHz: number | null;
  freqs: number[]; specFlame: number[]; specOther: number[];
  box: [number, number, number, number] | null;
  mask: HTMLCanvasElement;
}

/** part minimale de pixels « flamme qui scintille » pour retenir une fenêtre */
export const FLAME_MIN = 0.003;
export const BAND: [number, number] = [1.5, 12];
export const WINDOW_S = 2.4;
export const MIN_FPS = 10;

/** nombre d'images consécutives par fenêtre (pair, au plus 64) */
export const windowFrames = (fps: number) => Math.max(8, Math.min(64, Math.round(fps * WINDOW_S / 2) * 2));

export function analyseWindow(frames: Uint8ClampedArray[], w: number, h: number, fps: number, t0: number): SpecWindow {
  const n = frames.length, P = w * h;
  // luminance, couleur flamme (nombre d'images), moyennes RGB
  const Y = new Float32Array(n * P), colorCount = new Uint16Array(P), mr = new Float32Array(P), mg = new Float32Array(P), mb = new Float32Array(P);
  for (let k = 0; k < n; k++) {
    const d = frames[k];
    for (let i = 0; i < P; i++) {
      const r = d[i * 4], g = d[i * 4 + 1], b = d[i * 4 + 2];
      Y[k * P + i] = 0.299 * r + 0.587 * g + 0.114 * b;
      mr[i] += r; mg[i] += g; mb[i] += b;
      const mx = Math.max(r, g, b), mn = Math.min(r, g, b);
      if (r >= g && g > b && mx >= 170 && (mx - mn) / mx >= 0.25 && r - b >= 40) colorCount[i]++;
    }
  }
  // tables de la transformée de Fourier (fenêtre de Hann), fréquences > 0,3 Hz
  const hann = Float32Array.from({ length: n }, (_, k) => 0.5 - 0.5 * Math.cos((2 * Math.PI * k) / (n - 1)));
  const wsum = hann.reduce((s, v) => s + v * v, 0);
  const bins: number[] = []; for (let j = 1; j <= n / 2; j++) if ((j * fps) / n > 0.3) bins.push(j);
  const hi = Math.min(BAND[1], fps / 2 - 0.3);
  const inBand = bins.map((j) => (j * fps) / n >= BAND[0] && (j * fps) / n <= hi);
  const cosT = new Float32Array(bins.length * n), sinT = new Float32Array(bins.length * n);
  bins.forEach((j, q) => { for (let k = 0; k < n; k++) { const a = (2 * Math.PI * j * k) / n; cosT[q * n + k] = Math.cos(a) * hann[k]; sinT[q * n + k] = Math.sin(a) * hann[k]; } });
  const tt = Array.from({ length: n }, (_, k) => k - (n - 1) / 2), tt2 = tt.reduce((s, v) => s + v * v, 0);

  const specFlame = new Float64Array(bins.length), specOther = new Float64Array(bins.length);
  const y = new Float32Array(n), pw = new Float32Array(bins.length);
  const mask = document.createElement("canvas"); mask.width = w; mask.height = h;
  const mctx = mask.getContext("2d")!, img = mctx.createImageData(w, h);
  let nFlame = 0, nFlick = 0, nColor = 0, nVeg = 0, nGray = 0; const xs: number[] = [], ys: number[] = [];
  for (let i = 0; i < P; i++) {
    let mean = 0; for (let k = 0; k < n; k++) mean += Y[k * P + i]; mean /= n;
    let slope = 0; for (let k = 0; k < n; k++) slope += (Y[k * P + i] - mean) * tt[k]; slope /= tt2;
    for (let k = 0; k < n; k++) y[k] = Y[k * P + i] - mean - slope * tt[k];
    let band = 0, tot = 0;
    for (let q = 0; q < bins.length; q++) {
      let re = 0, im = 0; const o = q * n;
      for (let k = 0; k < n; k++) { re += y[k] * cosT[o + k]; im += y[k] * sinT[o + k]; }
      const p = re * re + im * im; pw[q] = p; tot += p; if (inBand[q]) band += p;
    }
    const amp = Math.sqrt(band / wsum), flick = amp > 8 && band / (tot + 1e-6) > 0.5, color = colorCount[i] >= 0.1 * n;
    const flame = flick && color;
    if (flick) nFlick++; if (color) nColor++;
    const spec = flame ? specFlame : specOther; for (let q = 0; q < bins.length; q++) spec[q] += pw[q];
    if (flame) { nFlame++; xs.push(i % w); ys.push((i / w) | 0); img.data[i * 4] = 255; img.data[i * 4 + 1] = 90; img.data[i * 4 + 2] = 20; img.data[i * 4 + 3] = 255; }
    else if (flick) { img.data[i * 4] = 190; img.data[i * 4 + 1] = 90; img.data[i * 4 + 2] = 255; img.data[i * 4 + 3] = 110; }
    const r = mr[i] / n, g = mg[i] / n, b = mb[i] / n, s = r + g + b + 1e-6, mx = Math.max(r, g, b), mn = Math.min(r, g, b);
    if ((2 * g - r - b) / s > 0.05) nVeg++;
    if ((mx - mn) / (mx + 1e-6) < 0.12 && mx >= 90 && mx <= 230) nGray++;
  }
  mctx.putImageData(img, 0, 0);
  const norm = (a: Float64Array, c: number) => Array.from(a, (v) => (c ? v / c : 0));
  const sf = norm(specFlame, nFlame), so = norm(specOther, P - nFlame);
  let peakHz: number | null = null;
  if (nFlame) { let best = -1; bins.forEach((j, q) => { if (inBand[q] && sf[q] > best) { best = sf[q]; peakHz = (j * fps) / n; } }); }
  let box: [number, number, number, number] | null = null;
  if (xs.length >= 3) { xs.sort((a, b) => a - b); ys.sort((a, b) => a - b); const qt = (a: number[], p: number) => a[Math.min(a.length - 1, Math.floor(p * a.length))]; box = [qt(xs, 0.02), qt(ys, 0.02), qt(xs, 0.98) + 1, qt(ys, 0.98) + 1]; }
  const t1 = t0 + n / fps;
  return { t: (t0 + t1) / 2, t0, t1, n, fps, w, h, flame: nFlame / P, flicker: nFlick / P, color: nColor / P, veg: nVeg / P, gray: nGray / P, peakHz,
    freqs: bins.map((j) => (j * fps) / n), specFlame: sf, specOther: so, box, mask };
}

/** Images/s d'une vidéo : écart minimal entre deux images affichées pendant une courte lecture (requestVideoFrameCallback). */
export async function estimateFps(v: HTMLVideoElement): Promise<number | null> {
  type RVFC = (cb: (now: number, meta: { mediaTime: number }) => void) => number;
  const rv = (v as unknown as { requestVideoFrameCallback?: RVFC }).requestVideoFrameCallback;
  if (!rv) return null;
  const start = v.currentTime, times: number[] = [];
  await new Promise<void>((res) => {
    const cb = (_: number, m: { mediaTime: number }) => { times.push(m.mediaTime); if (times.length < 14) rv.call(v, cb); else res(); };
    rv.call(v, cb); void v.play().catch(() => res()); setTimeout(res, 2500);
  });
  v.pause(); v.currentTime = start;
  const d = times.slice(1).map((t, i) => t - times[i]).filter((x) => x > 0.004).sort((a, b) => a - b);
  if (!d.length) return null;
  const fps = 1 / d[Math.floor(d.length * 0.25)];
  const common = [10, 12, 15, 20, 24, 25, 29.97, 30, 50, 59.94, 60].find((c) => Math.abs(c - fps) / c < 0.04);
  return common ?? Math.round(fps * 100) / 100;
}
