export type PredictionLabel = 'bona_fide' | 'spoof';

/** One 4 s analysis window (windows start every 2 s, so neighbours overlap). */
export interface WindowResult {
  start_seconds: number;
  end_seconds: number;
  spoof_score: number;
  prediction: PredictionLabel;
}

/** Response of POST /api/predict. */
export interface PredictionResponse {
  prediction: PredictionLabel;
  /** 0-1. Distance of the mean score from the decision threshold. Not a calibrated probability. */
  confidence: number;
  mean_spoof_score: number;
  decision_threshold: number;
  /** Share of windows flagged on their own. */
  spoof_window_ratio: number;
  /** When `truncated` is true this stops at about 61 and is not the true length. */
  duration_seconds: number;
  analysed_seconds: number;
  truncated: boolean;
  inference_time_ms: number;
  model_name: string;
  model_version: string;
  windows: WindowResult[];
  /** UUID of the saved history entry, or null when nothing was saved. */
  history_id: string | null;
}

export interface AnalysisResult extends PredictionResponse {
  isDemo: boolean; // true when produced by the mock service
}
