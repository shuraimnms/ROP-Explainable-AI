import { describe, expect, it } from "vitest";
import { validateFile } from "../src/lib/validation";

const f = (name: string, type: string, size = 1000) => new File([new Uint8Array(size)], name, { type });

describe("validateFile", () => {
  it("accepts common fundus image formats", () => {
    for (const n of ["a.jpg", "a.JPEG", "a.png", "a.bmp", "a.tif", "a.webp"]) expect(validateFile(f(n, ""))).toBeNull();
  });
  it("rejects non-images", () => {
    expect(validateFile(f("notes.txt", "text/plain"))).toMatch(/Unsupported/);
    expect(validateFile(f("x.pdf", "application/pdf"))).toMatch(/Unsupported/);
  });
  it("rejects empty and oversized files", () => {
    expect(validateFile(f("a.jpg", "image/jpeg", 0))).toMatch(/empty/);
    expect(validateFile(f("a.jpg", "image/jpeg", 11 * 1024 * 1024))).toMatch(/larger/);
  });
});
