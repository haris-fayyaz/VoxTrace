import axios from 'axios';

export const USE_MOCK = import.meta.env.VITE_USE_MOCK === 'true';

export const api = axios.create({
  baseURL: import.meta.env.VITE_API_BASE_URL ?? 'http://localhost:8000',
  timeout: 60000,
});

// ASSUMED paths. Edit in .env to match the real FastAPI routes.
export const ENDPOINTS = {
  predict: import.meta.env.VITE_PREDICT_PATH ?? '/predict',
  metrics: import.meta.env.VITE_METRICS_PATH ?? '/metrics',
  model: import.meta.env.VITE_MODEL_PATH ?? '/model',
  drift: import.meta.env.VITE_DRIFT_PATH ?? '/monitoring/drift',
};

export function errorMessage(e: unknown): string {
  if (axios.isAxiosError(e)) {
    if (e.code === 'ERR_CANCELED') return 'Analysis cancelled.';
    if (!e.response) return 'Cannot reach the VoxTrace API. Check that the backend is running and CORS allows this origin.';
    const detail = (e.response.data as { detail?: unknown } | undefined)?.detail;
    if (typeof detail === 'string') return detail;
    return `Request failed (${e.response.status}).`;
  }
  return e instanceof Error ? e.message : 'Something went wrong.';
}
