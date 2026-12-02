// DEMO DATA ONLY. Used when VITE_USE_MOCK=true. Nothing here comes from a live backend.
// The performance numbers are copied from the API contract example so the demo matches its shape.
import type { HistoryItem, HistoryList } from '../types/history';
import type { AnalysisResult, PredictionLabel, PredictionResponse, WindowResult } from '../types/prediction';
import type { DriftStatus, ModelInfo, PerformanceResponse, StatsResponse } from '../types/monitoring';

const THRESHOLD = 0.697;
const WINDOW = 4;
const HOP = 2;
const MAX_SECONDS = 60;
const r3 = (x: number) => Math.round(x * 1000) / 1000;
const clamp01 = (x: number) => Math.min(1, Math.max(0, x));

/** Duration of the picked file from its metadata (falls back to 12 s if the browser cannot read it). */
function readDuration(file: File): Promise<number> {
  return new Promise((resolve) => {
    const url = URL.createObjectURL(file);
    const a = new Audio();
    const done = (v: number) => { URL.revokeObjectURL(url); resolve(v); };
    a.onloadedmetadata = () => done(Number.isFinite(a.duration) && a.duration > 0 ? a.duration : 12);
    a.onerror = () => done(12);
    a.src = url;
  });
}

/** 4 s windows every 2 s. Up to 4 s gives one window. The last window may be aligned to the end. */
function windowStarts(analysed: number): number[] {
  if (analysed <= WINDOW) return [0];
  const starts: number[] = [];
  for (let s = 0; s + WINDOW <= analysed + 1e-9; s += HOP) starts.push(s);
  const last = starts[starts.length - 1] + WINDOW;
  if (last < analysed - 1e-9) starts.push(analysed - WINDOW);
  return starts;
}

/** Builds a prediction with the same shape and rules as the real API (4 s windows, 2 s hop, mean-score verdict). */
function buildMockPrediction(duration: number, spoofFile: boolean): PredictionResponse {
  const analysed = Math.min(duration, MAX_SECONDS);
  const windows: WindowResult[] = windowStarts(analysed).map((start) => {
    const score = r3(clamp01((spoofFile ? 0.82 : 0.2) + (Math.random() - 0.5) * 0.4));
    const prediction: PredictionLabel = score >= THRESHOLD ? 'spoof' : 'bona_fide';
    return { start_seconds: r3(start), end_seconds: r3(Math.min(start + WINDOW, analysed)), spoof_score: score, prediction };
  });
  const mean = windows.reduce((s, w) => s + w.spoof_score, 0) / windows.length;
  const prediction: PredictionLabel = mean >= THRESHOLD ? 'spoof' : 'bona_fide';
  const confidence = mean >= THRESHOLD
    ? 0.5 + (0.5 * (mean - THRESHOLD)) / (1 - THRESHOLD)
    : 0.5 + (0.5 * (THRESHOLD - mean)) / THRESHOLD;
  return {
    prediction,
    confidence: r3(confidence),
    mean_spoof_score: r3(mean),
    decision_threshold: THRESHOLD,
    spoof_window_ratio: r3(windows.filter((w) => w.prediction === 'spoof').length / windows.length),
    duration_seconds: r3(Math.min(duration, MAX_SECONDS + 1)),
    analysed_seconds: r3(analysed),
    truncated: duration > MAX_SECONDS,
    inference_time_ms: Math.round(300 + Math.random() * 200),
    model_name: 'demo-model',
    model_version: 'mock',
    windows,
    history_id: null,
  };
}

export async function mockAnalyze(file: File, saveHistory: boolean, signal?: AbortSignal): Promise<AnalysisResult> {
  const duration = await readDuration(file);
  await new Promise<void>((resolve, reject) => {
    const t = window.setTimeout(resolve, 1600);
    signal?.addEventListener('abort', () => { window.clearTimeout(t); reject(new DOMException('Aborted', 'AbortError')); });
  });
  const base = buildMockPrediction(duration, Math.random() < 0.4);
  const historyId = saveHistory ? mockHistoryAdd(base, file.name) : null;
  return { ...base, history_id: historyId, isDemo: true };
}

// ---- Demo history (in memory only; resets on reload). No audio, so audio_url is empty. ----
const RETENTION_DAYS = 7;
const DAY = 86400000;

function historyItem(base: PredictionResponse, id: string, filename: string, createdAt: number): HistoryItem {
  return {
    id,
    created_at: new Date(createdAt).toISOString(),
    expires_at: new Date(createdAt + RETENTION_DAYS * DAY).toISOString(),
    filename,
    prediction: base.prediction,
    confidence: base.confidence,
    mean_spoof_score: base.mean_spoof_score,
    decision_threshold: base.decision_threshold,
    spoof_window_ratio: base.spoof_window_ratio,
    duration_seconds: base.duration_seconds,
    analysed_seconds: base.analysed_seconds,
    truncated: base.truncated,
    model_version: base.model_version,
    audio_url: '',
    windows: base.windows,
  };
}

const newId = () => (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function' ? crypto.randomUUID() : `demo-${Date.now()}-${Math.round(Math.random() * 1e6)}`);

const nowMs = Date.now();
let mockItems: HistoryItem[] = [
  historyItem(buildMockPrediction(21.5, false), newId(), 'interview-clip.wav', nowMs - 2 * 3600000),
  historyItem(buildMockPrediction(12, true), newId(), 'voicemail-sample.mp3', nowMs - 1 * DAY),
  historyItem(buildMockPrediction(70, false), newId(), 'long-recording.m4a', nowMs - 3 * DAY),
];

function mockHistoryAdd(base: PredictionResponse, filename: string): string {
  const id = newId();
  mockItems = [historyItem(base, id, filename, Date.now()), ...mockItems];
  return id;
}

export function mockHistoryList(limit: number, offset: number): HistoryList {
  const live = mockItems.filter((i) => new Date(i.expires_at).getTime() > Date.now());
  return { total: live.length, retention_days: RETENTION_DAYS, items: live.slice(offset, offset + limit) };
}

/** Returns false when the entry does not exist (the real API answers 404). */
export function mockHistoryDelete(id: string): boolean {
  const before = mockItems.length;
  mockItems = mockItems.filter((i) => i.id !== id);
  return mockItems.length < before;
}

export function mockHistoryClear(): number {
  const n = mockItems.length;
  mockItems = [];
  return n;
}

export const MOCK_PERFORMANCE: PerformanceResponse = {
  metrics_split: 'test',
  metrics: { accuracy: 0.8956, precision: 0.993, recall: 0.7968, f1: 0.8842, eer: 0.1012, latency_ms: null },
  dev_metrics: { accuracy: 0.9782, precision: 0.9784, recall: 0.978, f1: 0.9782, eer: 0.0218, latency_ms: null },
  comparison_split: 'dev',
  comparison: [
    { model: 'Mel Spectrogram + CNN', accuracy: 0.9782, f1: 0.9782, eer: 0.0218, recall: 0.978, champion: true, run_url: null },
    { model: 'MFCC + SVM', accuracy: 0.8924, f1: 0.8924, eer: 0.1076, recall: 0.8924, champion: false, run_url: null },
    { model: 'MFCC + Random Forest', accuracy: 0.863, f1: 0.863, eer: 0.137, recall: 0.8628, champion: false, run_url: null },
  ],
};

export const MOCK_MODEL: ModelInfo = {
  name: 'voxtrace-spoof-detector',
  version: '1',
  architecture: 'Convolutional neural network',
  features: 'Log-mel spectrogram (64 bands)',
  registry_status: 'Champion',
  decision_threshold: THRESHOLD,
  trained_on: 'ASVspoof 2019 LA, balanced subset (5,160 training clips)',
  run_id: '0816bdb724ef426a80da843a578f27b3',
  mlflow_run_url: null,
};

export const MOCK_STATS: StatsResponse = {
  requests_total: 128,
  error_rate: 0.008,
  latency_ms_p50: 380,
  latency_ms_p95: 910,
  since: '2026-11-30T05:10:00Z',
};

const MOCK_DRIFT_FULL: DriftStatus = {
  status: 'drift_detected',
  threshold: 0.2,
  reference_samples: 4000,
  incoming_samples: 350,
  last_checked: '2026-11-30T06:00:00Z',
  retraining: 'evaluating',
  model_version: '1',
  history: [0.05, 0.07, 0.06, 0.09, 0.11, 0.14, 0.18, 0.23].map((score, i) => ({ date: `Day ${i + 1}`, score })),
  champion_vs_challenger: {
    champion: { version: '1', eer: 0.0218, recall: 0.978, f1: 0.9782 },
    challenger: { version: '2', eer: 0.0204, recall: 0.981, f1: 0.9796 },
    decision: 'pending',
    reason: 'Challenger is being evaluated against the champion on the dev split.',
    evaluated_at: '2026-11-30T06:30:00Z',
  },
  model_history: [
    { at: '2026-11-30T06:10:00Z', type: 'registered', version: '2', note: 'Candidate registered after retraining.' },
    { at: '2026-11-20T09:00:00Z', type: 'promoted', version: '1', note: 'Promoted to champion.' },
  ],
};

const MOCK_DRIFT_NONE: DriftStatus = {
  status: 'not_available',
  threshold: 0.2,
  reference_samples: 0,
  incoming_samples: 0,
  last_checked: null,
  retraining: 'idle',
  model_version: '1',
  history: [],
  champion_vs_challenger: null,
  model_history: null,
};

export const MOCK_DRIFT: DriftStatus = import.meta.env.VITE_MOCK_DRIFT === 'unavailable' ? MOCK_DRIFT_NONE : MOCK_DRIFT_FULL;
