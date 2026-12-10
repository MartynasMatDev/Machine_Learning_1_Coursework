/** Sklandus slinkimas į sekciją + URL fragmento atnaujinimas (be naršyklės istorijos šiukšlinimo). */
export function scrollToId(id: string) {
  const el = document.getElementById(id);
  if (!el) return;
  el.scrollIntoView({ behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "start" });
  history.replaceState(null, "", `#${id}`);
}

export const SECTIONS = [
  { id: "modeliai", key: "nav.models" },
  { id: "duomenys", key: "nav.data" },
  { id: "pozymiai", key: "nav.features" },
  { id: "prognoze", key: "nav.predict" },
  { id: "palyginimas", key: "nav.compare" },
] as const;
