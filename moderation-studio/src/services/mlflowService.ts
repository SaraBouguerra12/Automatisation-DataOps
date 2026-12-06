import { apiRequest } from "@/services/api";

export interface MlflowVariant {
  id: string;
  description: string;
  metrics: Record<string, number>;
}

export interface MlflowRun {
  run_id: string;
  run_name: string;
  status: string;
  start_time: number | null;
  end_time: number | null;
  params: Record<string, string>;
  metrics: Record<string, number>;
  tags: Record<string, string>;
  artifact_uri: string;
}

export interface MlflowExperiment {
  experiment: {
    id: string;
    name: string;
    artifact_location: string;
  };
  total_runs: number;
  evaluation: MlflowRun;
  variants: MlflowVariant[];
  runs: MlflowRun[];
  masking: Record<string, number>;
  significance: Record<string, number>;
}

export async function getMlflowExperiments(): Promise<MlflowExperiment> {
  return apiRequest<MlflowExperiment>("/mlflow/experiments");
}
