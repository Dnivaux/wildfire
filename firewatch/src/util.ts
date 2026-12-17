import type { Init } from "./types";

export const CLASS_COLORS = ["#3b82c4", "#3fb58e", "#e5c33b", "#f0902f", "#e5493a", "#b5179e"];
export const NEVER = 1e9;
export const U16_NEVER = 65535;

export function b64ToBytes(b64: string): Uint8Array {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}
export function b64ToU16(b64: string): Uint16Array {
  const b = b64ToBytes(b64);
  return new Uint16Array(b.buffer, b.byteOffset, b.byteLength >> 1);
}

let originMs = Date.UTC(2026, 6, 7, 22, 0);
export function setOrigin(init: Init) { originMs = Date.parse(init.origin_utc + ":00Z"); }
export const dateOf = (t: number) => new Date(originMs + t * 60000);

const fDay = new Intl.DateTimeFormat("fr-FR", { timeZone: "Europe/Paris", weekday: "short", day: "numeric", month: "short" });
const fHour = new Intl.DateTimeFormat("fr-FR", { timeZone: "Europe/Paris", hour: "2-digit", minute: "2-digit" });
const fFull = new Intl.DateTimeFormat("fr-FR", { timeZone: "Europe/Paris", weekday: "short", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
export const fmtDay = (t: number) => fDay.format(dateOf(t));
export const fmtHour = (t: number) => fHour.format(dateOf(t));
export const fmtFull = (t: number) => fFull.format(dateOf(t));
const fNum0 = new Intl.NumberFormat("fr-FR", { maximumFractionDigits: 0 });
const fNum1 = new Intl.NumberFormat("fr-FR", { maximumFractionDigits: 1 });
export const n0 = (x: number) => fNum0.format(x);
export const n1 = (x: number) => fNum1.format(x);

/** interpolation linéaire d'une série horaire à l'instant t (minutes) */
export function at(arr: number[], t: number): number {
  const h = Math.max(0, Math.min(arr.length - 1, t / 60));
  const i = Math.floor(h), j = Math.min(arr.length - 1, i + 1), f = h - i;
  return arr[i] * (1 - f) + arr[j] * f;
}
/** vent interpolé en composantes : renvoie [vitesse m/s, direction d'où il vient] */
export function windAt(speed: number[], dir: number[], t: number): [number, number] {
  const h = Math.max(0, Math.min(speed.length - 1, t / 60));
  const i = Math.floor(h), j = Math.min(speed.length - 1, i + 1), f = h - i;
  const uv = (k: number) => { const a = (dir[k] * Math.PI) / 180; return [-speed[k] * Math.sin(a), -speed[k] * Math.cos(a)]; };
  const [u0, v0] = uv(i), [u1, v1] = uv(j);
  const u = u0 * (1 - f) + u1 * f, v = v0 * (1 - f) + v1 * f;
  return [Math.hypot(u, v), (270 - (Math.atan2(v, u) * 180) / Math.PI + 360) % 360];
}
export const COMPASS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSO", "SO", "OSO", "O", "ONO", "NO", "NNO"];
export const compass = (deg: number) => COMPASS[Math.round(deg / 22.5) % 16];

export function classOf(fwi: number, th: number[]): number { let c = 0; for (const x of th) if (fwi >= x) c++; return c; }

export function destination(lon: number, lat: number, brg: number, dKm: number): [number, number] {
  const b = (brg * Math.PI) / 180;
  return [lon + (dKm * 1000 * Math.sin(b)) / (111320 * Math.cos((lat * Math.PI) / 180)), lat + (dKm * 1000 * Math.cos(b)) / 111320];
}
export function distKm(lon1: number, lat1: number, lon2: number, lat2: number): number {
  const lat = (lat1 + lat2) / 2;
  return Math.hypot((lon2 - lon1) * 111.32 * Math.cos((lat * Math.PI) / 180), (lat2 - lat1) * 111.32);
}
export function bearing(lon1: number, lat1: number, lon2: number, lat2: number): number {
  const f1 = (lat1 * Math.PI) / 180, f2 = (lat2 * Math.PI) / 180, dl = ((lon2 - lon1) * Math.PI) / 180;
  return ((Math.atan2(Math.sin(dl) * Math.cos(f2), Math.cos(f1) * Math.sin(f2) - Math.sin(f1) * Math.cos(f2) * Math.cos(dl)) * 180) / Math.PI + 360) % 360;
}
export const el = <K extends keyof HTMLElementTagNameMap>(tag: K, cls = "", html = ""): HTMLElementTagNameMap[K] => {
  const e = document.createElement(tag); if (cls) e.className = cls; if (html) e.innerHTML = html; return e;
};
export const $ = <T extends HTMLElement>(sel: string, root: ParentNode = document) => root.querySelector(sel) as T;
export const clamp = (x: number, a: number, b: number) => Math.min(b, Math.max(a, x));
export function throttle<A extends unknown[]>(fn: (...a: A) => void, ms: number) {
  let last = 0, timer: number | undefined, pending: A | undefined;
  return (...a: A) => {
    const now = performance.now();
    if (now - last >= ms) { last = now; fn(...a); } else { pending = a; if (timer === undefined) timer = window.setTimeout(() => { timer = undefined; last = performance.now(); if (pending) fn(...pending); }, ms - (now - last)); }
  };
}
export function debounce<A extends unknown[]>(fn: (...a: A) => void, ms: number) {
  let timer: number | undefined;
  return (...a: A) => { if (timer) clearTimeout(timer); timer = window.setTimeout(() => fn(...a), ms); };
}

const offFmt = new Intl.DateTimeFormat("en-US", { timeZone: "Europe/Paris", timeZoneName: "shortOffset" });
/** décalage de Paris par rapport à UTC (1 ou 2 h) à l'instant donné */
export function parisOffsetH(utcMs: number): number {
  const m = /GMT([+-]\d+)/.exec(offFmt.formatToParts(utcMs).find((p) => p.type === "timeZoneName")?.value ?? "");
  return m ? Number(m[1]) : 1;
}
/** "YYYY-MM-DDTHH:MM" (heure de Paris, été ou hiver) -> minutes depuis l'origine */
export function localToT(v: string): number {
  const naive = Date.parse(v + ":00Z");
  let utc = naive - parisOffsetH(naive - 2 * 3600000) * 3600000;
  utc = naive - parisOffsetH(utc) * 3600000;
  return (utc - originMs) / 60000;
}
/** minutes depuis l'origine -> "YYYY-MM-DDTHH:MM" (heure de Paris) */
export function tToLocal(t: number): string { const utc = originMs + t * 60000; return new Date(utc + parisOffsetH(utc) * 3600000).toISOString().slice(0, 16); }
/** "YYYY-MM-DDTHH:MM" (heure de Paris) -> "YYYY-MM-DDTHH:00" UTC (pour la zone libre) */
export function localToUtcHour(v: string): string { const naive = Date.parse(v + ":00Z"); let utc = naive - parisOffsetH(naive - 2 * 3600000) * 3600000; utc = naive - parisOffsetH(utc) * 3600000; return new Date(utc).toISOString().slice(0, 13) + ":00"; }
