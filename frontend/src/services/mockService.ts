// DEMO DATA ONLY. Nothing here comes from a real model. Used when VITE_USE_MOCK=true.
import type { AnalysisResult } from '../types/prediction';
import type { DriftStatus, MetricsPayload, ModelInfo } from '../types/monitoring';

export function mockAnalyze(signal?: AbortSignal): Promise<AnalysisResult> {
  return new Promise((resolve, reject) => {
    const t = window.setTimeout(() => {
      const spoof = Math.random() < 0.4;
      resolve({
        prediction: spoof ? 'spoof' : 'bona_fide',
        confidence: 0.78 + Math.random() * 0.2,
        model_name: 'demo-model',
        model_version: 'mock',
        inference_time_ms: Math.round(90 + Math.random() * 80),
        isDemo: true,
      });
    }, 2200);
    signal?.addEventListener('abort', () => {
      window.clearTimeout(t);
      reject(new DOMException('Aborted', 'AbortError'));
    });
  });
}

export const MOCK_METRICS: MetricsPayload = {
  metrics: { accuracy: 0.94, precision: 0.93, recall: 0.95, f1: 0.94, eer: 0.06, latency_ms: 118 },
  comparison: [
    { model: 'MFCC + SVM', accuracy: 0.88, f1: 0.87, eer: 0.12 },
    { model: 'MFCC + Random Forest', accuracy: 0.9, f1: 0.89, eer: 0.1 },
    { model: 'Mel Spectrogram + CNN', accuracy: 0.94, f1: 0.94, eer: 0.06 },
  ],
};

export const MOCK_MODEL: ModelInfo = {
  name: 'demo-model',
  version: 'mock',
  architecture: 'Placeholder (no real model connected)',
  features: 'Mel spectrogram (demo)',
  registry_status: 'Not registered (demo)',
};

export const MOCK_DRIFT: DriftStatus = {
  status: 'drift_detected',
  threshold: 0.2,
  reference_samples: 4000,
  incoming_samples: 350,
  last_checked: new Date().toISOString(),
  retraining: 'pending',
  model_version: 'mock',
  history: [0.05, 0.07, 0.06, 0.09, 0.11, 0.14, 0.18, 0.23].map((score, i) => ({ date: `Day ${i + 1}`, score })),
};
