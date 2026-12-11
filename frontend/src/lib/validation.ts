export const ACCEPTED_TYPES = ["image/jpeg", "image/png", "image/bmp", "image/tiff", "image/webp"];
export const ACCEPTED_EXT = [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"];
export const MAX_MB = 10;

/** Client-side pre-check. The backend re-validates by decoding the file. */
export function validateFile(file: File, maxMb = MAX_MB): string | null {
  const ext = file.name.includes(".") ? "." + file.name.split(".").pop()!.toLowerCase() : "";
  if (!ACCEPTED_EXT.includes(ext) && !ACCEPTED_TYPES.includes(file.type)) {
    return `Unsupported file type. Please upload ${ACCEPTED_EXT.join(", ")}.`;
  }
  if (file.size === 0) return "The file is empty.";
  if (file.size > maxMb * 1024 * 1024) return `File is larger than ${maxMb} MB.`;
  return null;
}
