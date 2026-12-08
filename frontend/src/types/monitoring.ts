export interface ModelMetrics {
  accuracy: number;
  /** Spoof class. */
  precision: number;
  /** Spoof class. */
  recall: number;
  f1: number;
  eer: number;
  /** Measured median, or null when nothing has been measured. */
  latency_ms: number | null;
}
export interface ModelComparisonRow {
  model: string;
  accuracy: number;
  f1: number;
  eer: number;
  recall: number;
  champion: boolean;
  run_url: string | null;
}
/** Response of GET /api/performance. */
export interface PerformanceResponse {
  metrics_split: string;
  metrics: ModelMetrics;
  dev_metrics: ModelMetrics;
  comparison_split: string;
  comparison: ModelComparisonRow[];
}
/** Response of GET /api/model. Fields after `registry_status` are optional. */
export interface ModelInfo {
  name: string;
  version: string;
  architecture: string;
  features: string;
  registry_status: string;
  decision_threshold?: number;
  trained_on?: string;
  run_id?: string;
  mlflow_run_url?: string | null;
}
/** Response of GET /api/stats. Latency fields are null when there are no requests. */
export interface StatsResponse {
  requests_total: number;
  error_rate: number;
  latency_ms_p50: number | null;
  latency_ms_p95: number | null;
  since: string;
}

export interface DriftPoint { date: string; score: number }
export interface ModelSnapshot { version: string; eer: number; recall: number; f1: number }
export type RetrainDecision = 'pending' | 'promoted' | 'rolled_back';
export interface ChampionChallenger {
  champion: ModelSnapshot;
  challenger: ModelSnapshot;
  decision: RetrainDecision;
  reason: string;
  evaluated_at: string;
}
export interface ModelEvent {
  at: string;
  type: 'registered' | 'promoted' | 'rolled_back';
  version: string;
  note: string;
}
/** Response of GET /api/drift. When status is "not_available" the counts are 0 and the optional objects are null. */
export interface DriftStatus {
  status: 'stable' | 'drift_detected' | 'insufficient_data' | 'not_available';
  threshold: number;
  reference_samples: number;
  incoming_samples: number;
  last_checked: string | null;
  retraining: 'idle' | 'pending' | 'evaluating' | 'promoted' | 'rolled_back';
  model_version: string;
  history: DriftPoint[];
  champion_vs_challenger?: ChampionChallenger | null;
  model_history?: ModelEvent[] | null;
  max_psi?: number | null;
  score_ks_p_value?: number | null;
  min_samples?: number | null;
  reasons?: string[];
}
export interface Demo<T> { data: T; isDemo: boolean }
