import { Link } from "react-router-dom";
import { ArrowRight, Brain, Eye, Layers, ShieldCheck } from "lucide-react";
import { useBackend, useHistory } from "../lib/useApi";

export default function Dashboard() {
  const { model, error } = useBackend();
  const rows = useHistory();
  const rop = rows.filter((r) => r.label === "ROP").length;
  const last7 = rows.filter((r) => Date.now() - Date.parse(r.timestamp) < 7 * 864e5).length;
  const mean = rows.length ? rows.reduce((s, r) => s + r.probabilityRop, 0) / rows.length : 0;

  // Simple distribution of P(ROP) over this browser's history (10 bins).
  const bins = Array.from({ length: 10 }, (_, i) => rows.filter((r) => Math.min(9, Math.floor(r.probabilityRop * 10)) === i).length);
  const peak = Math.max(1, ...bins);

  return (
    <div className="dashboard">
      <section className="hero card">
        <div>
          <span className="eyebrow">EfficientNet-B3 · Grad-CAM · Explainable AI</span>
          <h2>Retinopathy of prematurity screening, with the model's evidence on screen.</h2>
          <p>Upload a retinal fundus image to run binary ROP / No ROP inference and see a Grad-CAM heatmap of the regions that drove the output.</p>
          <Link to="/analyze" className="btn primary">Start an analysis <ArrowRight size={16} /></Link>
        </div>
        <div className="hero-art" aria-hidden><div className="ring r1" /><div className="ring r2" /><div className="ring r3" /><Eye size={56} /></div>
      </section>

      <div className="stats">
        <div className="card stat"><span className="stat-label">Analyses (this browser)</span><span className="stat-value">{rows.length}</span><span className="stat-foot">{last7} in the last 7 days</span></div>
        <div className="card stat"><span className="stat-label">Model output = ROP</span><span className="stat-value">{rop}</span><span className="stat-foot">{rows.length ? ((rop / rows.length) * 100).toFixed(0) : 0}% of analyses</span></div>
        <div className="card stat"><span className="stat-label">Mean P(ROP)</span><span className="stat-value">{rows.length ? mean.toFixed(2) : "—"}</span><span className="stat-foot">across stored history</span></div>
        <div className="card stat"><span className="stat-label">Model</span>
          <span className={`stat-value sm ${model?.status === "trained" ? "ok" : "warn"}`}>{error ? "Offline" : model ? (model.status === "trained" ? "Trained" : "Demo") : "…"}</span>
          <span className="stat-foot">{model ? `threshold ${model.threshold}` : error ?? "connecting"}</span></div>
      </div>

      <div className="grid-2">
        <section className="card">
          <div className="card-head"><h2>P(ROP) distribution</h2><span className="muted small">local history</span></div>
          <div className="histogram" role="img" aria-label="Histogram of predicted probabilities">
            {bins.map((b, i) => (
              <div key={i} className="bar-col"><div className="bar" style={{ height: `${(b / peak) * 100}%` }} title={`${b} analyses`} /><span>{(i / 10).toFixed(1)}</span></div>
            ))}
          </div>
          {!rows.length && <p className="muted small">No analyses yet.</p>}
        </section>
        <section className="card">
          <div className="card-head"><h2>Pipeline</h2></div>
          <ol className="pipeline">
            <li><Layers size={18} /><div><b>Preprocess</b><span>Resize 300×300, Gaussian blur, CLAHE on LAB lightness</span></div></li>
            <li><Brain size={18} /><div><b>EfficientNet-B3</b><span>ImageNet backbone → GAP → Dense 256 → sigmoid P(ROP)</span></div></li>
            <li><Eye size={18} /><div><b>Grad-CAM</b><span>Gradient-weighted activations of <code>top_conv</code> (10×10)</span></div></li>
            <li><ShieldCheck size={18} /><div><b>Report</b><span>PDF export, history without file names or patient data</span></div></li>
          </ol>
        </section>
      </div>
    </div>
  );
}
