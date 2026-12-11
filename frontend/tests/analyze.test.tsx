import { describe, expect, it, vi } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import App from "../src/App";
import { MODEL, PREDICTION, json, mockFetch } from "./fixtures";
import { loadHistory } from "../src/lib/history";

function renderAt(path: string) {
  return render(<MemoryRouter initialEntries={[path]}><App /></MemoryRouter>);
}

describe("Analyze workflow", () => {
  it("uploads, predicts, shows Grad-CAM and stores anonymised history", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(mockFetch({
      "/api/health": () => json({ status: "ok", version: "1", model_loaded: true, model_status: "untrained_demo" }),
      "/api/model": () => json(MODEL),
      "/api/predict": () => json(PREDICTION),
    }) as typeof fetch);
    renderAt("/analyze");
    expect(await screen.findByRole("alert", { name: "" })).toHaveTextContent(/Demo mode/);

    const file = new File([new Uint8Array(2000)], "patient_001_GA28.jpg", { type: "image/jpeg" });
    await userEvent.upload(screen.getByTestId("file-input"), file);
    await userEvent.click(screen.getByRole("button", { name: /Analyze image/ }));

    expect(await screen.findByTestId("verdict")).toHaveTextContent("ROP");
    expect(screen.getByText(/Demo output/)).toBeInTheDocument();
    expect(screen.getByRole("img", { name: /P\(ROP\) 73.0 percent/ })).toBeInTheDocument();
    expect(screen.getByLabelText("Grad-CAM visualisation")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("tab", { name: "Heatmap" }));
    expect(screen.getByAltText("heatmap_png")).toBeInTheDocument();

    const predictCall = fetchSpy.mock.calls.find(([u]) => String(u).endsWith("/api/predict"))!;
    expect((predictCall[1] as RequestInit).method).toBe("POST");
    const h = loadHistory();
    expect(h).toHaveLength(1);
    expect(JSON.stringify(h)).not.toContain("patient_001");
  });

  it("rejects an invalid file client-side without calling the API", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(mockFetch({
      "/api/health": () => json({ status: "ok", version: "1", model_loaded: true, model_status: "trained" }),
      "/api/model": () => json({ ...MODEL, status: "trained" }),
    }) as typeof fetch);
    renderAt("/analyze");
    const bad = new File(["hello"], "notes.txt", { type: "text/plain" });
    await userEvent.upload(screen.getByTestId("file-input"), bad, { applyAccept: false });
    expect(await screen.findByText(/Unsupported file type/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Analyze image/ })).toBeDisabled();
    expect(fetchSpy.mock.calls.some(([u]) => String(u).endsWith("/api/predict"))).toBe(false);
  });

  it("shows the backend error message for a non-fundus image", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(mockFetch({
      "/api/health": () => json({ status: "ok", version: "1", model_loaded: true, model_status: "trained" }),
      "/api/model": () => json({ ...MODEL, status: "trained" }),
      "/api/predict": () => json({ detail: "This does not look like a retinal fundus photograph" }, 422),
    }) as typeof fetch);
    renderAt("/analyze");
    await userEvent.upload(screen.getByTestId("file-input"), new File([new Uint8Array(10)], "cat.jpg", { type: "image/jpeg" }));
    await userEvent.click(screen.getByRole("button", { name: /Analyze image/ }));
    expect(await screen.findByText(/does not look like a retinal fundus/)).toBeInTheDocument();
  });

  it("shows Offline when the backend is unreachable", async () => {
    vi.spyOn(globalThis, "fetch").mockRejectedValue(new TypeError("Failed to fetch"));
    renderAt("/");
    await waitFor(() => expect(screen.getAllByText("Offline").length).toBeGreaterThan(0));
  });
});

describe("Pages render", () => {
  it.each(["/", "/history", "/model", "/about"])("%s", async (path) => {
    vi.spyOn(globalThis, "fetch").mockImplementation(mockFetch({
      "/api/health": () => json({ status: "ok", version: "1", model_loaded: true, model_status: "trained" }),
      "/api/model": () => json({ ...MODEL, status: "trained" }),
    }) as typeof fetch);
    renderAt(path);
    expect(await screen.findAllByText(/ROP/)).not.toHaveLength(0);
    expect(screen.queryByText(/Demo mode:/)).not.toBeInTheDocument();
  });
});
