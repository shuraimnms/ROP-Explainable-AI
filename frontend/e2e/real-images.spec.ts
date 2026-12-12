import { expect, test } from "@playwright/test";
import fs from "node:fs";
import path from "node:path";

// Optional: runs only when REAL_IMAGES_DIR points at real fundus photos you are allowed to use locally.
const DIR = process.env.REAL_IMAGES_DIR;
test.skip(!DIR, "set REAL_IMAGES_DIR to a folder of real fundus images");

test("real fundus photos through the real UI and backend", async ({ page }) => {
  const errors: string[] = [];
  page.on("console", (m) => m.type() === "error" && errors.push(m.text()));
  const files = fs.readdirSync(DIR!).filter((f) => /\.(jpe?g|png)$/i.test(f) && fs.statSync(path.join(DIR!, f)).size > 0);
  expect(files.length).toBeGreaterThan(0);
  for (const f of files) {
    await page.goto("/analyze");
    await page.getByTestId("file-input").setInputFiles(path.join(DIR!, f));
    const resp = page.waitForResponse((r) => r.url().endsWith("/api/predict"));
    await page.getByRole("button", { name: /Analyze image/ }).click();
    const r = await resp;
    expect(r.status(), f).toBe(200);
    const body = await r.json();
    await expect(page.getByTestId("verdict")).toHaveText(body.prediction.label);
    await page.getByRole("tab", { name: "Overlay" }).click();
    const ok = await page.getByAltText("overlay_png").evaluate((i: HTMLImageElement) => i.complete && i.naturalWidth === 300);
    expect(ok, f).toBe(true);
  }
  expect(errors, errors.join("\n")).toEqual([]);
  await page.goto("/history");
  await expect(page.locator("tbody tr")).toHaveCount(files.length);
});
