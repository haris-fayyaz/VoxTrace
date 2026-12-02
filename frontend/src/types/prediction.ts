export type PredictionLabel = 'bona_fide' | 'spoof';

// ADAPT THIS to the real FastAPI response. Only prediction and confidence are treated as required.
export interface PredictionResponse {
  prediction: PredictionLabel;
  confidence: number; // 0-1 (values above 1 are treated as percentages)
  model_name?: string;
  model_version?: string;
  inference_time_ms?: number;
}

export interface AnalysisResult extends PredictionResponse {
  isDemo: boolean; // true when produced by the mock service
}
