import { Fragment } from "react";
import { useBackend } from "../lib/useApi";

export default function ModelPage() {
  const { model, error } = useBackend();
  if (error) return <section className="card"><h2>Model</h2><div className="alert">Backend unreachable: {error}</div></section>;
  if (!model) return <section className="card"><h2>Model</h2><p className="muted">Loading…</p></section>;
  const rows: [string, string][] = [
    ["Status", model.status === "trained" ? "Trained checkpoint loaded" : "UNTRAINED DEMO (ImageNet backbone + random head)"],
    ["Checkpoint", model.source],
    ["SHA-256", model.checkpoint_sha256 ?? "—"],
    ["Architecture", model.architecture],
    ["Input", JSON.stringify(model.input_shape)],
    ["Output", `${JSON.stringify(model.output_shape)} · sigmoid P(ROP)`],
    ["Classes", model.class_names.map((c, i) => `${i} = ${c}`).join(", ")],
    ["Decision threshold", String(model.threshold)],
    ["Grad-CAM layer", model.gradcam_layer],
    ["Clinically validated", model.clinically_validated ? "yes" : "no"],
  ];
  return (
    <div className="stack">
      <section className="card">
        <div className="card-head"><h2>Loaded model</h2></div>
        <dl className="kv wide">{rows.map(([k, v]) => <Fragment key={k}><dt>{k}</dt><dd>{v}</dd></Fragment>)}</dl>
      </section>
      <section className="card">
        <div className="card-head"><h2>Preprocessing</h2></div>
        <dl className="kv wide">{Object.entries(model.preprocessing ?? {}).map(([k, v]) => <Fragment key={k}><dt>{k}</dt><dd>{String(v)}</dd></Fragment>)}</dl>
      </section>
      <section className="card">
        <div className="card-head"><h2>Using a trained checkpoint</h2></div>
        <p>Train with <code>backend/training/train.py</code> on a dataset you are licensed to use, then set <code>ROP_MODEL_PATH</code> on the backend.
          Report only metrics produced by <code>training/evaluate.py</code> on the patient-level test split.</p>
      </section>
    </div>
  );
}
