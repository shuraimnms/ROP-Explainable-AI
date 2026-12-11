import type { Health } from "../lib/api";

export default function StatusPill({ health, error }: { health: Health | null; error: string | null }) {
  if (error) return <span className="pill pill-red" title={error}>Offline</span>;
  if (!health) return <span className="pill pill-grey">Connecting…</span>;
  if (!health.model_loaded) return <span className="pill pill-amber">Model not loaded</span>;
  return health.model_status === "trained"
    ? <span className="pill pill-green">Trained model</span>
    : <span className="pill pill-amber">Demo model</span>;
}
