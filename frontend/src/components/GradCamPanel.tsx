import { useState } from "react";
import type { PredictResponse } from "../lib/api";

const VIEWS = [
  { key: "compare", label: "Compare" },
  { key: "overlay_png", label: "Overlay" },
  { key: "heatmap_png", label: "Heatmap" },
  { key: "enhanced_png", label: "Enhanced (CLAHE)" },
  { key: "original_png", label: "Input" },
] as const;

export default function GradCamPanel({ result }: { result: PredictResponse }) {
  const [view, setView] = useState<(typeof VIEWS)[number]["key"]>("compare");
  const [split, setSplit] = useState(50);
  const src = (k: keyof PredictResponse["images"]) => `data:image/png;base64,${result.images[k]}`;

  return (
    <section className="card gradcam" aria-label="Grad-CAM visualisation">
      <div className="card-head">
        <h2>Grad-CAM explainability</h2>
        <div className="tabs" role="tablist">
          {VIEWS.map((v) => (
            <button key={v.key} role="tab" aria-selected={view === v.key} className={`tab ${view === v.key ? "active" : ""}`} onClick={() => setView(v.key)}>
              {v.label}
            </button>
          ))}
        </div>
      </div>
      {view === "compare" ? (
        <div className="compare">
          <div className="compare-stage" style={{ ["--split" as string]: `${split}%` }}>
            <img src={src("original_png")} alt="Input fundus image" />
            <img src={src("overlay_png")} alt="Grad-CAM overlay" className="compare-top" />
            <div className="compare-handle" />
          </div>
          <label className="slider-row">
            <span>Input</span>
            <input type="range" min={0} max={100} value={split} onChange={(e) => setSplit(+e.target.value)} aria-label="Comparison slider" />
            <span>Overlay</span>
          </label>
        </div>
      ) : (
        <div className="single-view"><img src={src(view)} alt={view} /></div>
      )}
      <div className="legend">
        <span className="legend-bar" />
        <div className="legend-text"><span>Low influence</span><span>High influence</span></div>
      </div>
      <p className="muted small">
        Gradients of <b>P({result.gradcam.target_class})</b> at layer <code>{result.gradcam.layer}</code> ({result.gradcam.resolution.join("×")} grid),
        upsampled to 300×300. A heatmap shows where the network's evidence came from, not a lesion segmentation.
      </p>
    </section>
  );
}
