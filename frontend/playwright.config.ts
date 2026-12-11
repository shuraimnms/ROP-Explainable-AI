import { defineConfig, devices } from "@playwright/test";

// Expects the backend on :8000 and `npm run dev` on :5173 (see docs/TESTING.md).
export default defineConfig({
  testDir: "./e2e",
  timeout: 90_000,
  retries: 0,
  use: { baseURL: process.env.E2E_BASE_URL ?? "http://127.0.0.1:5173", channel: process.env.PW_CHANNEL ?? "chrome", trace: "off" },
  projects: [
    { name: "desktop", use: { viewport: { width: 1440, height: 1000 } } },
    { name: "mobile", use: { ...devices["Pixel 7"], channel: process.env.PW_CHANNEL ?? "chrome" } },
  ],
});
