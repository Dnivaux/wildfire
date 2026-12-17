import type { EnsView, Init, SimView } from "./types";
import { CLASS_COLORS, at, classOf, clamp, compass, fmtDay, fmtFull, n0, n1, windAt } from "./util";

interface Rows { band: [number, number]; temp: [number, number]; wind: [number, number]; area: [number, number]; axis: number }

/** Frise chronologique : danger FWI, température/humidité, vent, surface brûlée simulée ; curseur glissant. */
export class Timeline {
  private ctx: CanvasRenderingContext2D;
  private W = 0; private H = 0;
  private L = 52; private R = 16;
  private rows!: Rows;
  private t = 0;
  private sup: SimView | null = null; private free: SimView | null = null; private ens: EnsView | null = null;
  private raf = 0; private dragging = false;
  onTime: (t: number) => void = () => {};

  constructor(private canvas: HTMLCanvasElement, private init: Init, private tip: HTMLElement) {
    this.ctx = canvas.getContext("2d")!;
    new ResizeObserver(() => this.resize()).observe(canvas);
    canvas.addEventListener("pointerdown", (e) => { this.dragging = true; canvas.setPointerCapture(e.pointerId); this.pick(e); });
    canvas.addEventListener("pointermove", (e) => { if (this.dragging) this.pick(e); this.hover(e); });
    canvas.addEventListener("pointerup", () => (this.dragging = false));
    canvas.addEventListener("pointerleave", () => (this.tip.hidden = true));
    this.resize();
  }

  setData(sup: SimView | null, free: SimView | null, ens: EnsView | null) { this.sup = sup; this.free = free; this.ens = ens; this.schedule(); }
  setTime(t: number) { this.t = t; this.schedule(); }
  private schedule() { if (!this.raf) this.raf = requestAnimationFrame(() => { this.raf = 0; this.draw(); }); }

  private resize() {
    const r = this.canvas.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
    this.W = r.width; this.H = r.height;
    this.canvas.width = Math.round(r.width * dpr); this.canvas.height = Math.round(r.height * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const H = this.H;
    this.rows = { band: [8, 28], temp: [36, 36 + (H - 92) * 0.34], wind: [36 + (H - 92) * 0.34 + 8, 36 + (H - 92) * 0.34 + 8 + (H - 92) * 0.22], area: [0, 0], axis: H - 20 };
    this.rows.area = [this.rows.wind[1] + 10, H - 26];
    this.schedule();
  }

  private x(t: number) { return this.L + (t / (this.init.hours * 60)) * (this.W - this.L - this.R); }
  private tOf(px: number) { return clamp(((px - this.L) / (this.W - this.L - this.R)) * this.init.hours * 60, 0, this.init.hours * 60); }
  private pick(e: PointerEvent) { const r = this.canvas.getBoundingClientRect(); this.onTime(this.tOf(e.clientX - r.left)); }

  private hover(e: PointerEvent) {
    const r = this.canvas.getBoundingClientRect(), px = e.clientX - r.left;
    if (px < this.L || px > this.W - this.R) { this.tip.hidden = true; return; }
    const t = this.tOf(px), w = this.init.weather, th = this.init.class_thresholds;
    const [ws, wd] = windAt(w.wind_ms, w.wind_dir, t), fwi = at(w.fwi, t), h = Math.min(this.init.hours, Math.round(t / 60));
    this.tip.hidden = false;
    this.tip.innerHTML = `<b>${fmtFull(t)}</b><br>T ${n1(at(w.temp, t))} °C · HR ${n0(at(w.rh, t))} %<br>Vent ${n1(ws)} m/s d'${compass(wd)} (${n0(wd)}°)<br>FWI ${n1(fwi)} · ${this.init.class_names[classOf(fwi, th)]}`
      + (this.sup ? `<br>Surface simulée : ${n0(this.sup.resp.area_h[h] ?? 0)} ha` + (this.free ? ` (feu libre ${n0(this.free.resp.area_h[h] ?? 0)} ha)` : "") : "");
    const tw = 230, left = clamp(e.clientX + 14, 8, window.innerWidth - tw - 8);
    this.tip.style.left = `${left}px`; this.tip.style.top = `${r.top + this.rows.band[1] - 120 + (e.clientY - r.top) * 0.0}px`;
    this.tip.style.top = `${Math.max(8, e.clientY - 120)}px`;
  }

  draw() {
    const c = this.ctx, { W, H, L, R } = this, init = this.init, w = init.weather, T = init.hours;
    c.clearRect(0, 0, W, H);
    const pw = W - L - R, rows = this.rows;
    c.font = "10.5px -apple-system, system-ui, sans-serif"; c.textBaseline = "middle";

    // --- bande de danger FWI horaire
    for (let h = 0; h < T; h++) {
      c.fillStyle = CLASS_COLORS[classOf(w.fwi[h], init.class_thresholds)];
      c.globalAlpha = 0.88; c.fillRect(this.x(h * 60), rows.band[0], pw / T + 0.6, rows.band[1] - rows.band[0]);
    }
    c.globalAlpha = 1; c.fillStyle = "#8796a6"; c.textAlign = "right"; c.fillText("FWI", L - 8, (rows.band[0] + rows.band[1]) / 2);

    // --- jours (séparateurs + étiquettes)
    c.strokeStyle = "rgba(255,255,255,0.08)"; c.lineWidth = 1; c.textAlign = "center"; c.fillStyle = "#8796a6";
    for (let d = 0; d <= T / 24; d++) {
      const x = this.x(d * 1440); c.beginPath(); c.moveTo(x, rows.band[1] + 4); c.lineTo(x, rows.axis - 2); c.stroke();
      if (d < T / 24) c.fillText(fmtDay(d * 1440 + 720), x + (pw / (T / 24)) / 2, rows.axis + 8);
    }
    c.strokeStyle = "rgba(255,255,255,0.035)";
    for (let h = 6; h < T; h += 6) if (h % 24) { const x = this.x(h * 60); c.beginPath(); c.moveTo(x, rows.band[1] + 4); c.lineTo(x, rows.axis - 2); c.stroke(); }

    // --- température et humidité
    const [t0, t1] = rows.temp, ph = t1 - t0;
    const line = (arr: number[], lo: number, hi: number, color: string, wd: number) => {
      c.beginPath(); c.strokeStyle = color; c.lineWidth = wd;
      arr.slice(0, T).forEach((v, h) => { const x = this.x(h * 60), y = t1 - ((v - lo) / (hi - lo)) * ph; h ? c.lineTo(x, y) : c.moveTo(x, y); });
      c.stroke();
    };
    line(w.rh, 0, 100, "rgba(53,208,186,0.95)", 1.6);
    line(w.temp, 8, 40, "rgba(255,150,70,0.98)", 1.8);
    c.textAlign = "right"; c.fillStyle = "rgba(255,150,70,0.95)"; c.fillText("T °C", L - 8, t0 + 6); c.fillText("40", L - 8, t0 + 18);
    c.fillStyle = "rgba(53,208,186,0.95)"; c.fillText("HR %", L - 8, t1 - 22); c.fillText("0", L - 8, t1 - 8);

    // --- vent : barres de vitesse + flèches de transport de la fumée
    const [w0, w1] = rows.wind, wh = w1 - w0;
    for (let h = 0; h < T; h++) {
      const bh = Math.min(1, w.wind_ms[h] / 10) * wh;
      c.fillStyle = "rgba(170,185,205,0.28)"; c.fillRect(this.x(h * 60), w1 - bh, pw / T - 0.4, bh);
    }
    c.fillStyle = "#8796a6"; c.textAlign = "right"; c.fillText("Vent", L - 8, w0 + 9); c.fillText("10 m/s", L - 8, w0 + 21);
    for (let h = 1; h < T; h += 3) {
      const x = this.x(h * 60 + 30), to = ((w.wind_dir[h] + 180) * Math.PI) / 180, y = w0 + wh * 0.42;
      c.save(); c.translate(x, y); c.rotate(to); c.beginPath(); c.moveTo(0, -6); c.lineTo(3.4, 4); c.lineTo(0, 2); c.lineTo(-3.4, 4); c.closePath();
      c.fillStyle = "rgba(255,190,100,0.95)"; c.fill(); c.restore();
    }

    // --- surface brûlée (échelle log)
    const [a0, a1] = rows.area, ah = a1 - a0, LOGMAX = 5;
    const ya = (v: number) => a1 - (Math.log10(Math.max(1, v)) / LOGMAX) * ah;
    c.strokeStyle = "rgba(255,255,255,0.07)"; c.fillStyle = "#5d6b7a"; c.textAlign = "right";
    for (let p = 0; p <= LOGMAX; p++) {
      const y = a1 - (p / LOGMAX) * ah; c.beginPath(); c.moveTo(L, y); c.lineTo(W - R, y); c.stroke();
      if (p % 1 === 0) c.fillText(p === 0 ? "1 ha" : n0(10 ** p), L - 8, y);
    }
    if (this.ens) {
      const q = this.ens.resp.area_q; c.beginPath();
      q.forEach((v, h) => { const x = this.x(h * 60), y = ya(v[2]); h ? c.lineTo(x, y) : c.moveTo(x, y); });
      for (let h = q.length - 1; h >= 0; h--) c.lineTo(this.x(h * 60), ya(q[h][0]));
      c.closePath(); c.fillStyle = "rgba(255,106,61,0.20)"; c.fill();
    }
    const curve = (sim: SimView | null, color: string, dash: number[], wd: number) => {
      if (!sim) return; const a = sim.resp.area_h; c.beginPath(); c.setLineDash(dash); c.strokeStyle = color; c.lineWidth = wd; let started = false;
      a.forEach((v, h) => { if (v <= 0) return; const x = this.x(h * 60), y = ya(v); started ? c.lineTo(x, y) : c.moveTo(x, y); started = true; });
      c.stroke(); c.setLineDash([]);
    };
    curve(this.free, "rgba(255,190,90,0.9)", [5, 4], 1.5);
    curve(this.sup, "#ff6a3d", [], 2.2);
    for (const r of init.references) {
      const x = this.x(r.t_min), y = ya(r.area_ha);
      c.beginPath(); c.arc(x, y, 5, 0, 6.3); c.fillStyle = r.role === "validation" ? "#a78bfa" : "#35d0ba"; c.fill(); c.strokeStyle = "#fff"; c.lineWidth = 1.5; c.stroke();
      c.fillStyle = "#cfd8e2"; c.textAlign = "right"; c.fillText(`${n0(r.area_ha)} ha`, x - 8, y - 1);
    }
    // foyers : repères verticaux
    for (const ev of init.events) {
      if (ev.kind === "info" || ev.lon == null) continue;
      const x = this.x(ev.t_min); c.strokeStyle = ev.kind === "main" ? "rgba(255,106,61,0.8)" : "rgba(255,179,64,0.55)"; c.lineWidth = 1; c.setLineDash([2, 3]);
      c.beginPath(); c.moveTo(x, rows.band[1]); c.lineTo(x, a1); c.stroke(); c.setLineDash([]);
      c.beginPath(); c.arc(x, rows.band[0] - 2, 3.2, 0, 6.3); c.fillStyle = ev.kind === "main" ? "#ff6a3d" : "#ffb340"; c.fill();
    }
    const fx = this.x(init.default_params.fix_min); if (init.default_params.fix_min < T * 60) { c.strokeStyle = "rgba(95,224,165,0.6)"; c.setLineDash([6, 4]); c.beginPath(); c.moveTo(fx, rows.band[1]); c.lineTo(fx, a1); c.stroke(); c.setLineDash([]); c.fillStyle = "#5fe0a5"; c.textAlign = "left"; c.fillText("fixé", fx + 4, a0 + 6); }

    // --- curseur
    const cx = this.x(this.t);
    c.strokeStyle = "#fff"; c.lineWidth = 1.5; c.beginPath(); c.moveTo(cx, rows.band[0] - 6); c.lineTo(cx, rows.axis - 2); c.stroke();
    c.fillStyle = "#fff"; c.beginPath(); c.moveTo(cx - 6, rows.band[0] - 7); c.lineTo(cx + 6, rows.band[0] - 7); c.lineTo(cx, rows.band[0] + 1); c.closePath(); c.fill();
    c.fillStyle = "rgba(255,255,255,0.9)"; c.textAlign = cx > W - 90 ? "right" : "left";
    c.fillText(fmtFull(this.t), cx + (cx > W - 90 ? -9 : 9), rows.axis - 9);
    c.textAlign = "left"; c.fillStyle = "#cfd8e2";
    // légendes
    c.fillStyle = "#ff6a3d"; c.fillRect(L + 6, a0 + 4, 14, 2.4); c.fillStyle = "#cfd8e2"; c.fillText("avec lutte", L + 25, a0 + 5);
    c.strokeStyle = "rgba(255,190,90,0.9)"; c.setLineDash([4, 3]); c.beginPath(); c.moveTo(L + 90, a0 + 5); c.lineTo(L + 104, a0 + 5); c.stroke(); c.setLineDash([]);
    c.fillStyle = "#cfd8e2"; c.fillText("feu libre", L + 109, a0 + 5);
    if (this.ens) { c.fillStyle = "rgba(255,106,61,0.45)"; c.fillRect(L + 160, a0 + 1, 14, 8); c.fillStyle = "#cfd8e2"; c.fillText(`${this.ens.resp.n} membres (p10-p90)`, L + 179, a0 + 5); }
    c.fillStyle = "#35d0ba"; c.beginPath(); c.arc(L + 330, a0 + 5, 4, 0, 6.3); c.fill(); c.fillStyle = "#cfd8e2"; c.fillText("observation (calage)", L + 338, a0 + 5);
    c.fillStyle = "#a78bfa"; c.beginPath(); c.arc(L + 460, a0 + 5, 4, 0, 6.3); c.fill(); c.fillStyle = "#cfd8e2"; c.fillText("validation", L + 468, a0 + 5);
  }
}
