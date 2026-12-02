import type { PredictionLabel, WindowResult } from './prediction';

/** One saved analysis. Response item of GET /api/history. */
export interface HistoryItem {
  id: string;
  created_at: string;
  expires_at: string;
  filename: string;
  prediction: PredictionLabel;
  /** 0-1, score-based, not a calibrated probability. */
  confidence: number;
  mean_spoof_score: number;
  decision_threshold: number;
  spoof_window_ratio: number;
  duration_seconds: number;
  analysed_seconds: number;
  truncated: boolean;
  model_version: string;
  /** Temporary link (about 15 minutes), usable directly as an <audio> src. Empty in demo mode. */
  audio_url: string;
  windows: WindowResult[];
}

/** Response of GET /api/history. Newest first. */
export interface HistoryList {
  total: number;
  retention_days: number;
  items: HistoryItem[];
}

/** Response of DELETE /api/history. */
export interface DeleteAllResponse { deleted: number }
