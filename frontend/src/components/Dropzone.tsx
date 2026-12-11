import { useRef, useState } from "react";
import { UploadCloud } from "lucide-react";
import { ACCEPTED_EXT } from "../lib/validation";

export default function Dropzone({ onFile, disabled }: { onFile: (f: File) => void; disabled?: boolean }) {
  const input = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);
  return (
    <div
      className={`dropzone ${over ? "over" : ""} ${disabled ? "disabled" : ""}`}
      onDragOver={(e) => { e.preventDefault(); setOver(true); }}
      onDragLeave={() => setOver(false)}
      onDrop={(e) => { e.preventDefault(); setOver(false); const f = e.dataTransfer.files?.[0]; if (f) onFile(f); }}
      onClick={() => !disabled && input.current?.click()}
      role="button"
      tabIndex={0}
      onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && input.current?.click()}
      aria-label="Upload a retinal fundus image"
    >
      <UploadCloud size={40} />
      <p className="dz-title">Drop a retinal fundus image here</p>
      <p className="muted">or click to browse · {ACCEPTED_EXT.join(" ")} · max 10 MB</p>
      <input ref={input} type="file" accept={ACCEPTED_EXT.join(",")} hidden data-testid="file-input"
        onChange={(e) => { const f = e.target.files?.[0]; if (f) onFile(f); e.target.value = ""; }} />
    </div>
  );
}
