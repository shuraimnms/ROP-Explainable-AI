import { useState } from "react";
import { Download, Trash2 } from "lucide-react";
import { clearHistory, historyToCsv } from "../lib/history";
import { useHistory } from "../lib/useApi";

export default function History() {
  const rows = useHistory();
  const [armed, setArmed] = useState(false);
  const exportCsv = () => {
    const url = URL.createObjectURL(new Blob([historyToCsv(rows)], { type: "text/csv" }));
    const a = document.createElement("a");
    a.href = url; a.download = "rop-vision-history.csv"; a.click();
    setTimeout(() => URL.revokeObjectURL(url), 2000);
  };
  return (
    <section className="card">
      <div className="card-head">
        <h2>Prediction history</h2>
        <div className="row-gap">
          <button className="btn ghost sm" onClick={exportCsv} disabled={!rows.length}><Download size={14} /> CSV</button>
          <button className="btn ghost sm danger" onClick={() => (armed ? (clearHistory(), setArmed(false)) : setArmed(true))} onBlur={() => setArmed(false)} disabled={!rows.length}><Trash2 size={14} /> {armed ? "Click again to confirm" : "Clear"}</button>
        </div>
      </div>
      <p className="muted small">Stored only in this browser. Contains an image hash, the model output and a timestamp: no file names, images or patient details.</p>
      {!rows.length ? <div className="empty">No analyses yet.</div> : (
        <div className="table-wrap">
          <table>
            <thead><tr><th>Time</th><th>Image hash</th><th>Output</th><th>P(ROP)</th><th>Threshold</th><th>Model</th></tr></thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.id}>
                  <td>{new Date(r.timestamp).toLocaleString()}</td>
                  <td><code>{r.hash}</code></td>
                  <td><span className={`tag ${r.label === "ROP" ? "pos" : "neg"}`}>{r.label}</span></td>
                  <td>{r.probabilityRop.toFixed(4)}</td>
                  <td>{r.threshold}</td>
                  <td>{r.modelStatus === "trained" ? "trained" : "demo"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
