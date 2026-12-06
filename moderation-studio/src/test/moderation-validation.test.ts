import { describe, it, expect } from "vitest";
import { validateImageFile, canSubmitAnalysis } from "@/lib/moderation-validation";
import { mapPredictionResponse } from "@/services/moderationService";

describe("validateImageFile", () => {
  it("accepts png", () => expect(validateImageFile({ name: "a.png", type: "image/png", size: 1000 })).toBeNull());
  it("rejects gif", () => expect(validateImageFile({ name: "a.gif", type: "image/gif", size: 1000 })).not.toBeNull());
  it("rejects over 10 MB", () =>
    expect(validateImageFile({ name: "a.jpg", type: "image/jpeg", size: 11 * 1024 * 1024 })).not.toBeNull());
});

describe("canSubmitAnalysis", () => {
  it("needs image and text", () => {
    expect(canSubmitAnalysis(null, "hello")).toBe(false);
    expect(canSubmitAnalysis({}, "   ")).toBe(false);
    expect(canSubmitAnalysis({}, "hello")).toBe(true);
  });
});

describe("mapPredictionResponse", () => {
  it("maps 1 to hateful", () => expect(mapPredictionResponse({ label: 1, probability: 0.8 }).label).toBe("Contenu haineux"));
  it("throws without a class", () => expect(() => mapPredictionResponse({ probability: 0.5 })).toThrow());
});
