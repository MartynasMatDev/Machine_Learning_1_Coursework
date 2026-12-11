/** localStorage su apsauga (privatus režimas, užblokuota saugykla). */
export const store = {
  get(key: string): string | null {
    try {
      return window.localStorage.getItem(`nt.${key}`);
    } catch {
      return null;
    }
  },
  set(key: string, value: string) {
    try {
      window.localStorage.setItem(`nt.${key}`, value);
    } catch {
      /* ignoruojama */
    }
  },
};
