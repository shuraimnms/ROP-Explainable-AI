import { useEffect, useState } from "react";
import { getHealth, getModel, type Health, type ModelInfo } from "./api";
import { loadHistory, type HistoryEntry } from "./history";

export function useBackend() {
  const [health, setHealth] = useState<Health | null>(null);
  const [model, setModel] = useState<ModelInfo | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let alive = true;
    Promise.all([getHealth(), getModel()])
      .then(([h, m]) => alive && (setHealth(h), setModel(m)))
      .catch((e: Error) => alive && setError(e.message || "Backend unreachable"));
    return () => {
      alive = false;
    };
  }, []);
  return { health, model, error };
}

export function useHistory() {
  const [rows, setRows] = useState<HistoryEntry[]>(() => loadHistory());
  useEffect(() => {
    const sync = () => setRows(loadHistory());
    window.addEventListener("rop-history", sync);
    window.addEventListener("storage", sync);
    return () => {
      window.removeEventListener("rop-history", sync);
      window.removeEventListener("storage", sync);
    };
  }, []);
  return rows;
}
