/**
 * Prediction history kept ONLY in this browser (localStorage).
 * No filenames, images or patient data are stored: just a short content hash, the model
 * output and a timestamp. The original project wrote filenames (which in public ROP datasets
 * encode gestational age / birth weight) to a server-side CSV; this was changed on purpose.
 */
export interface HistoryEntry {
  id: string;
  hash: string; // first 12 hex chars of the SHA-256 of the image bytes
  timestamp: string;
  label: "ROP" | "No ROP";
  probabilityRop: number;
  threshold: number;
  modelStatus: string;
}

const KEY = "rop-vision-history-v1";
const LIMIT = 200;

export function loadHistory(): HistoryEntry[] {
  try {
    const raw = localStorage.getItem(KEY);
    const parsed = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

export function addHistory(entry: HistoryEntry): HistoryEntry[] {
  const next = [entry, ...loadHistory()].slice(0, LIMIT);
  localStorage.setItem(KEY, JSON.stringify(next));
  window.dispatchEvent(new Event("rop-history"));
  return next;
}

export function clearHistory(): void {
  localStorage.removeItem(KEY);
  window.dispatchEvent(new Event("rop-history"));
}

export function historyToCsv(rows: HistoryEntry[]): string {
  const head = "timestamp,image_hash,model_output,p_rop,threshold,model_status";
  const body = rows.map((r) => [r.timestamp, r.hash, r.label, r.probabilityRop.toFixed(6), r.threshold, r.modelStatus].join(","));
  return [head, ...body].join("\n");
}
