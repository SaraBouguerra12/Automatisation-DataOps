export const ACCEPTED_IMAGE_TYPES = ["image/jpeg", "image/png", "image/webp"] as const;
export const ACCEPTED_EXTENSIONS = ["jpg", "jpeg", "png", "webp"] as const;
export const MAX_IMAGE_BYTES = 10 * 1024 * 1024;
export const MAX_TEXT_LENGTH = 2000;

export function validateImageFile(file: { name: string; type: string; size: number }): string | null {
  const ext = file.name.split(".").pop()?.toLowerCase() ?? "";
  const typeOk = (ACCEPTED_IMAGE_TYPES as readonly string[]).includes(file.type);
  const extOk = (ACCEPTED_EXTENSIONS as readonly string[]).includes(ext);
  if (!typeOk || !extOk) return "Format non pris en charge. Utilisez JPG, JPEG, PNG ou WEBP.";
  if (file.size > MAX_IMAGE_BYTES) return `Image trop volumineuse (${formatBytes(file.size)}). Maximum : 10 Mo.`;
  return null;
}

export function canSubmitAnalysis(image: unknown, text: string): boolean {
  return image != null && text.trim().length > 0 && text.length <= MAX_TEXT_LENGTH;
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} o`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} Ko`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} Mo`;
}
