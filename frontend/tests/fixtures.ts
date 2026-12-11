import type { PredictResponse } from "../src/lib/api";

const PX = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==";

export const MODEL = {
  status: "untrained_demo" as const, architecture: "EfficientNet-B3", source: "imagenet+random", checkpoint_sha256: null,
  input_shape: [null, 300, 300, 3], output_shape: [null, 1], class_names: ["No ROP", "ROP"], gradcam_layer: "top_conv",
  threshold: 0.5, clinically_validated: false, preprocessing: { image_size: 300 },
};

export const PREDICTION: PredictResponse = {
  request_id: "abc123def456", image_sha256: "f".repeat(64),
  prediction: { label: "ROP", class_index: 1, probability_rop: 0.73, probability_no_rop: 0.27, predicted_class_probability: 0.73, threshold: 0.5, task: "binary" },
  model: MODEL,
  fundus_check: { passed: true, dark_fraction: 0.3, min_dark_fraction: 0.0556, enforced: true },
  gradcam: { layer: "top_conv", target_class: "ROP", resolution: [10, 10] },
  images: { original_png: PX, enhanced_png: PX, heatmap_png: PX, overlay_png: PX },
  input: { width: 640, height: 640 },
  timing_ms: { preprocess: 5, inference_and_gradcam: 150, render: 5, total: 160 },
  disclaimer: "Research prototype.",
  warning: "UNTRAINED DEMO MODEL",
};

export function mockFetch(routes: Record<string, () => Response>) {
  return (input: RequestInfo | URL) => {
    const url = String(input);
    const key = Object.keys(routes).find((k) => url.endsWith(k));
    return Promise.resolve(key ? routes[key]() : new Response("not found", { status: 404 }));
  };
}
export const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
