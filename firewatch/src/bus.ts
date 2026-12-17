import type { ObsSeed } from "./types";

/** Contenu transmis de l'espace Vidéo à la carte : une observation convertie en graine « rayon ». */
export interface ToMapPayload {
  seed: ObsSeed;
  cam: { lon: number; lat: number; az: number; fov: number };
  rays: { az: number; cls: string }[];
  label: string;
}

/** Liaison entre les deux espaces (évite les imports circulaires) ; renseignée par app.ts. */
export const bus = {
  toMap: (_p: ToMapPayload): void => {},
  setServerChip: (_ok: boolean | null, _text: string): void => {},
};
