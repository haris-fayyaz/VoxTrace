export interface ModelMetrics { accuracy: number; precision: number; recall: number; f1: number; eer: number; latency_ms: number }
export interface ModelComparisonRow { model: string; accuracy: number; f1: number; eer: number }
export interface MetricsPayload { metrics: ModelMetrics; comparison: ModelComparisonRow[] }
export interface ModelInfo { name: string; version: string; architecture: string; features: string; registry_status: string }
export interface DriftPoint { date: string; score: number }
export interface DriftStatus {
  status: 'stable' | 'drift_detected';
  threshold: number;
  reference_samples: number;
  incoming_samples: number;
  last_checked: string;
  retraining: 'idle' | 'pending' | 'evaluating';
  model_version: string;
  history: DriftPoint[];
}
export interface Demo<T> { data: T; isDemo: boolean }
