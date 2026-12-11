import { expect, test } from "@playwright/test";
import path from "node:path";
import { fileURLToPath } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));

const SAMPLE = path.resolve(HERE, "../../samples/synthetic/synthetic_fundus_1.jpg");
const SHOTS = path.resolve(HERE, "../../docs/screenshots");

test("full workflow against the real backend: upload -> inference -> Grad-CAM -> report -> history", async ({ page }, info) => {
  const errors: string[] = [];
  page.on("console", (m) => m.type() === "error" && errors.push(m.text()));
  page.on("pageerror", (e) => errors.push(String(e)));
  const tag = info.project.name;

  await page.goto("/");
  await expect(page.getByText("Demo model").first()).toBeVisible({ timeout: 30_000 });
  await page.screenshot({ path: `${SHOTS}/${tag}-dashboard.png`, fullPage: true });

  await page.goto("/analyze");
  await page.getByTestId("file-input").setInputFiles(SAMPLE);
  await expect(page.getByAltText("Selected fundus preview")).toBeVisible();
  await page.screenshot({ path: `${SHOTS}/${tag}-upload.png`, fullPage: true });

  const resp = page.waitForResponse((r) => r.url().endsWith("/api/predict"));
  await page.getByRole("button", { name: /Analyze image/ }).click();
  const r = await resp;
  expect(r.status()).toBe(200);
  const body = await r.json();
  expect(body.model.status).toBe("untrained_demo");
  await expect(page.getByTestId("verdict")).toHaveText(body.prediction.label);
  await expect(page.getByText("Demo output (untrained head)")).toBeVisible();
  await expect(page.getByLabel("Grad-CAM visualisation")).toBeVisible();
  await page.waitForTimeout(600);
  await page.screenshot({ path: `${SHOTS}/${tag}-results.png`, fullPage: true });

  await page.getByRole("tab", { name: "Heatmap" }).click();
  await expect(page.getByAltText("heatmap_png")).toBeVisible();
  const ok = await page.getByAltText("heatmap_png").evaluate((img: HTMLImageElement) => img.complete && img.naturalWidth === 300);
  expect(ok).toBe(true);
  await page.getByRole("tab", { name: "Overlay" }).click();
  await page.getByLabel("Grad-CAM visualisation").screenshot({ path: `${SHOTS}/${tag}-gradcam-overlay.png` });

  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: /Export PDF report/ }).click();
  const dl = await download;
  expect(dl.suggestedFilename()).toMatch(/^rop-vision-report-.*\.pdf$/);

  await page.goto("/history");
  await expect(page.locator("tbody tr")).toHaveCount(1);
  await expect(page.locator("tbody")).not.toContainText("synthetic_fundus");
  await page.screenshot({ path: `${SHOTS}/${tag}-history.png`, fullPage: true });

  await page.goto("/model");
  await expect(page.getByText("top_conv").first()).toBeVisible();
  await page.screenshot({ path: `${SHOTS}/${tag}-model.png`, fullPage: true });
  await page.goto("/about");
  await page.screenshot({ path: `${SHOTS}/${tag}-about.png`, fullPage: true });

  expect(errors, errors.join("\n")).toEqual([]);
});

test("rejects a non-image and a non-fundus image", async ({ page }) => {
  await page.goto("/analyze");
  await page.getByTestId("file-input").setInputFiles({ name: "notes.txt", mimeType: "text/plain", buffer: Buffer.from("hello") });
  await expect(page.getByText(/Unsupported file type/)).toBeVisible();

  // A plain white PNG passes client checks but fails the backend fundus check (HTTP 422).
  const white = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAIAAAACACAIAAABMXPacAAABd0lEQVR4Ae3BMQEAAAwCIO1flgiL4TMo8naKvJ0ib6fI2ynydoq8nSJvp8jbKfJ2irydIm+nyNsp8naKvJ0ib6fI2ynydoq8nSJvp8jbKfJ2irydIm+nyNsp8naKvJ0ib6fI2ynydoq8nSJvp8jbKfJ2irydIm+nyNsp8naKvJ0ib6fI2ynydoq8nSJvp8jbKfJ2irydIm+nyNsp8naKvJ0ib6fI2ynydoq8nSJvp8jbKfJ2irydIm+nyNsp8naKvJ0ib6fI2ynydoq8nSJvp8jbKfJ2irydIm+nyNsp8naKvJ0ib6fI2ynydoq8nSJvp8jbKfJ2irydIm+nyNsp8naKvJ0ib6fI2ynydoq8nSJvp8jbKfJ2irydIm+nyNsp8naKvJ0ib6fI2ynydoq8nSJvp8jbKfJ2irydIm+nyNsp8naKvJ0ib6fI2ynydoq8nSJvp8jbKfJ2irydIm+nyNsp8naKvJ0ib6fI2ynydoq8nSJvp8jbOSYRaJDIp1ZhAAAAAElFTkSuQmCC", "base64");
  await page.getByTestId("file-input").setInputFiles({ name: "white.png", mimeType: "image/png", buffer: white });
  const resp = page.waitForResponse((r) => r.url().endsWith("/api/predict"));
  await page.getByRole("button", { name: /Analyze image/ }).click();
  expect((await resp).status()).toBe(422);
  await expect(page.getByText(/does not look like a retinal fundus/)).toBeVisible();
});

test("mobile navigation drawer", async ({ page }, info) => {
  test.skip(info.project.name !== "mobile");
  await page.goto("/");
  await page.getByLabel("Open menu").click();
  await expect(page.getByRole("link", { name: "History" })).toBeVisible();
  await page.screenshot({ path: `${SHOTS}/mobile-menu.png` });
  await page.getByRole("link", { name: "History" }).click();
  await expect(page).toHaveURL(/history/);
});
