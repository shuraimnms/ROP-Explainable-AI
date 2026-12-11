import { useEffect, useState } from "react";
import { AlertTriangle, Download, FileImage, Loader2, RotateCcw, ScanEye } from "lucide-react";
import Dropzone from "../components/Dropzone";
import GradCamPanel from "../components/GradCamPanel";
import ProbabilityGauge from "../components/ProbabilityGauge";
import { downloadReport, predict, type PredictResponse } from "../lib/api";
import { addHistory } from "../lib/history";
import { validateFile } from "../lib/validation";

export default function Analyze() {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [result, setResult] = useState<PredictResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [reportBusy, setReportBusy] = useState(false);

  useEffect(() => () => { if (preview) URL.revokeObjectURL(preview); }, [preview]);

  const choose = (f: File) => {
    setResult(null);
    const problem = validateFile(f);
    if (problem) { setError(problem); setFile(null); setPreview(null); return; }
    setError(null);
    setFile(f);
    setPreview(URL.createObjectURL(f));
  };

  const run = async () => {
    if (!file) return;
    setBusy(true); setError(null);
    try {
      const r = await predict(file);
      setResult(r);
      addHistory({
        id: r.request_id, hash: r.image_sha256.slice(0, 12), timestamp: new Date().toISOString(),
        label: r.prediction.label, probabilityRop: r.prediction.probability_rop,
        threshold: r.prediction.threshold, modelStatus: r.model.status,
      });
    } catch (e) {
      setError((e as Error).message || "Analysis failed");
    } finally {
      setBusy(false);
    }
  };

  const report = async () => {
    if (!file || !result) return;
    setReportBusy(true);
    try {
      const blob = await downloadReport(file);
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url; a.download = `rop-vision-report-${result.request_id}.pdf`; a.click();
      setTimeout(() => URL.revokeObjectURL(url), 2000);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setReportBusy(false);
    }
  };

  const reset = () => { setFile(null); setPreview(null); setResult(null); setError(null); };
  const demo = result?.model.status === "untrained_demo";

  return (
    <div className="analyze">
      <div className="grid-2">
        <section className="card">
          <div className="card-head"><h2>1 · Upload</h2>{file && <button className="btn ghost sm" onClick={reset}><RotateCcw size={14} /> Reset</button>}</div>
          {!preview ? (
            <Dropzone onFile={choose} disabled={busy} />
          ) : (
            <div className="preview">
              <img src={preview} alt="Selected fundus preview" />
              <div className="preview-meta"><FileImage size={14} /> {(file!.size / 1024).toFixed(0)} KB · {file!.type || "image"}</div>
            </div>
          )}
          {error && <div className="alert" role="alert"><AlertTriangle size={16} /> {error}</div>}
          <button className="btn primary block" disabled={!file || busy} onClick={run}>
            {busy ? <><Loader2 className="spin" size={16} /> Running EfficientNet-B3 + Grad-CAM…</> : <><ScanEye size={16} /> Analyze image</>}
          </button>
          <p className="muted small">The file name is never sent to history. Images are processed in memory and not stored by the API.</p>
        </section>

        <section className="card result-card" aria-live="polite">
          <div className="card-head"><h2>2 · Model output</h2>{result && <span className="muted small">#{result.request_id}</span>}</div>
          {!result ? (
            <div className="empty">Upload an image and run the analysis to see the model output.</div>
          ) : (
            <>
              {demo && <div className="alert warn"><AlertTriangle size={16} /> {result.warning}</div>}
              <div className={`verdict ${result.prediction.label === "ROP" ? "pos" : "neg"} ${demo ? "demo" : ""}`}>
                <span className="verdict-kicker">{demo ? "Demo output (untrained head)" : "Binary model output"}</span>
                <span className="verdict-label" data-testid="verdict">{result.prediction.label}</span>
                <span className="verdict-sub">{(result.prediction.predicted_class_probability * 100).toFixed(1)}% model probability for this class</span>
              </div>
              <ProbabilityGauge value={result.prediction.probability_rop} threshold={result.prediction.threshold} />
              <dl className="kv">
                <dt>P(ROP)</dt><dd>{result.prediction.probability_rop.toFixed(4)}</dd>
                <dt>P(No ROP)</dt><dd>{result.prediction.probability_no_rop.toFixed(4)}</dd>
                <dt>Fundus check</dt><dd>{result.fundus_check.passed ? "passed" : "failed"} (dark fraction {result.fundus_check.dark_fraction})</dd>
                <dt>Latency</dt><dd>{result.timing_ms.total} ms (model + Grad-CAM {result.timing_ms.inference_and_gradcam} ms)</dd>
              </dl>
              <button className="btn secondary block" onClick={report} disabled={reportBusy}>
                {reportBusy ? <Loader2 className="spin" size={16} /> : <Download size={16} />} Export PDF report
              </button>
              <p className="muted small">{result.prediction.task}. {result.disclaimer}</p>
            </>
          )}
        </section>
      </div>
      {result && <GradCamPanel result={result} />}
    </div>
  );
}
