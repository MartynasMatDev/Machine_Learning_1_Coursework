import { useCallback, useEffect, useState } from "react";
import { api, ApiError } from "./api";

const cache = new Map<string, Promise<unknown>>();

/** Kešuojamas GET (modelių sąrašas, statistika ir pasirinkimai serverio gyvavimo metu nesikeičia). */
function cached<T>(key: string, fn: () => Promise<T>): Promise<T> {
  let p = cache.get(key) as Promise<T> | undefined;
  if (!p) {
    p = fn();
    cache.set(key, p);
    p.catch(() => cache.delete(key));
  }
  return p;
}

export interface AsyncState<T> {
  data: T | null;
  error: ApiError | null;
  loading: boolean;
  reload: () => void;
}

function useCached<T>(key: string, fn: () => Promise<T>): AsyncState<T> {
  const [state, setState] = useState<{ data: T | null; error: ApiError | null }>({ data: null, error: null });
  const [n, setN] = useState(0);
  useEffect(() => {
    let alive = true;
    cached(key, fn)
      .then((data) => alive && setState({ data, error: null }))
      .catch((e) => alive && setState({ data: null, error: e instanceof ApiError ? e : new ApiError(0, String(e)) }));
    return () => {
      alive = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, n]);
  const reload = useCallback(() => {
    cache.delete(key);
    setState({ data: null, error: null });
    setN((x) => x + 1);
  }, [key]);
  return { ...state, loading: !state.data && !state.error, reload };
}

export const useModels = () => useCached("models", api.models);
export const useStats = () => useCached("stats", api.stats);
export const useOptions = () => useCached("options", api.options);
