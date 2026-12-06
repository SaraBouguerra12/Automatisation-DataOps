import { apiRequest } from "@/services/api";

export interface DataDistribution {
  source: string;
  split: string;
  label: string;
  count: number;
}

export interface QualityTest {
  name: string;
  status: string;
  detail: string;
}

export interface PreprocessingEvent {
  step: string;
  source?: string;
  status?: string;
  rows?: number;
  raw?: number;
  kept?: number;
  images_rejected?: number;
  empty_texts?: number;
  orphans?: number;
  by_source?: Record<string, number>;
  ts?: string;
}

export interface PreprocessingCounter {
  source: string;
  kind: string;
  reason: string;
  n: number;
}

export interface DataQuality {
  dataset: {
    manifest_rows: number;
    sources: {
      hateful_memes: number;
      sentiment140: number;
    };
  };
  images: {
    total: number;
    source: string;
    minimum_side_pixels: number;
    below_minimum: number;
    formats: Record<string, number> | null;
    distributions: DataDistribution[];
  };
  text: {
    total: number;
    source: string;
    distributions: DataDistribution[];
  };
  preprocessing: {
    events: PreprocessingEvent[];
    counters: PreprocessingCounter[];
    alignment: Array<{
      step: string;
      n_groups: number;
      multi_sample_groups: number;
      largest: number;
      ts?: string;
    }>;
    configuration: Record<string, number>;
  };
  modalities: {
    image_and_text: number;
    text_only: number;
    without_image_intentional: number;
    without_text: number;
  };
  quality: {
    tests_total: number;
    passed: number;
    failed: number;
    warnings: number;
    manifest_rows: number;
    tests: QualityTest[];
  };
  validation: {
    status: string;
    tests_total: number;
    passed: number;
    failed: number;
    warnings: number;
  };
  distributions: DataDistribution[];
}

export async function getDataQuality(): Promise<DataQuality> {
  return apiRequest<DataQuality>("/data/quality");
}
