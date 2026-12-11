export type ModelStatus = "trained" | "untrained_demo";

export interface ModelInfo {
  status: ModelStatus;
  architecture: string;
  source: string;
  checkpoint_sha256: string | null;
  input_shape: (number | null)[];
  output_shape: (number | null)[];
  class_names: string[];
  gradcam_layer: string;
  threshold: number;
  clinically_validated: boolean;
  preprocessing?: Record<string, string | number>;
  accepted_extensions?: string[];
  max_upload_mb?: number;
}

export interface PredictResponse {
  request_id: string;
  image_sha256: string;
  prediction: {
    label: "ROP" | "No ROP";
    class_index: number;
    probability_rop: number;
    probability_no_rop: number;
    predicted_class_probability: number;
    threshold: number;
    task: string;
  };
  model: ModelInfo;
  fundus_check: { passed: boolean; dark_fraction: number; min_dark_fraction: number; enforced: boolean };
  gradcam: { layer: string; target_class: string; resolution: number[] };
  images: { original_png: string; enhanced_png: string; heatmap_png: string; overlay_png: string };
  input: { width: number; height: number };
  timing_ms: { preprocess: number; inference_and_gradcam: number; render: number; total: number };
  disclaimer: string;
  warning?: string;
}

export interface Health {
  status: string;
  version: string;
  model_loaded: boolean;
  model_status?: ModelStatus;
}

export const API_BASE = (import.meta.env.VITE_API_BASE_URL ?? "").replace(/\/$/, "");

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

async function handle<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = res.statusText || `HTTP ${res.status}`;
    try {
      const body = await res.json();
      if (typeof body.detail === "string") detail = body.detail;
      else if (Array.isArray(body.detail)) detail = body.detail.map((d: { msg: string }) => d.msg).join("; ");
    } catch {
      /* non-JSON error body */
    }
    throw new ApiError(res.status, detail);
  }
  return res.json() as Promise<T>;
}

export const getHealth = () => fetch(`${API_BASE}/api/health`).then((r) => handle<Health>(r));
export const getModel = () => fetch(`${API_BASE}/api/model`).then((r) => handle<ModelInfo>(r));

export function predict(file: File): Promise<PredictResponse> {
  const fd = new FormData();
  fd.append("image", file);
  return fetch(`${API_BASE}/api/predict`, { method: "POST", body: fd }).then((r) => handle<PredictResponse>(r));
}

export async function downloadReport(file: File): Promise<Blob> {
  const fd = new FormData();
  fd.append("image", file);
  const res = await fetch(`${API_BASE}/api/report`, { method: "POST", body: fd });
  if (!res.ok) await handle(res);
  return res.blob();
}
