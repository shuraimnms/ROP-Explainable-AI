import { describe, expect, it } from "vitest";
import { addHistory, clearHistory, historyToCsv, loadHistory } from "../src/lib/history";

const entry = (id: string) => ({ id, hash: "abcdef123456", timestamp: "2026-01-01T00:00:00Z", label: "ROP" as const, probabilityRop: 0.8, threshold: 0.5, modelStatus: "trained" });

describe("history", () => {
  it("stores newest first and never includes file names", () => {
    addHistory(entry("1"));
    addHistory(entry("2"));
    const rows = loadHistory();
    expect(rows.map((r) => r.id)).toEqual(["2", "1"]);
    expect(JSON.stringify(rows)).not.toMatch(/\.jpe?g|\.png/i);
  });
  it("caps at 200 entries and clears", () => {
    for (let i = 0; i < 210; i++) addHistory(entry(String(i)));
    expect(loadHistory()).toHaveLength(200);
    clearHistory();
    expect(loadHistory()).toHaveLength(0);
  });
  it("survives corrupt storage", () => {
    localStorage.setItem("rop-vision-history-v1", "{not json");
    expect(loadHistory()).toEqual([]);
  });
  it("exports CSV", () => {
    expect(historyToCsv([entry("1")]).split("\n")[1]).toBe("2026-01-01T00:00:00Z,abcdef123456,ROP,0.800000,0.5,trained");
  });
});
