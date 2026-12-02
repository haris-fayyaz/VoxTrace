import axios from 'axios';

export const USE_MOCK = import.meta.env.VITE_USE_MOCK === 'true';

// Anonymous visitor id: a UUID v4 generated once and kept in localStorage. It scopes history and nothing else.
const VISITOR_KEY = 'vt-visitor-id';
let memoryVisitorId: string | null = null;

function uuidV4(): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') return crypto.randomUUID();
  return 'xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx'.replace(/[xy]/g, (c) => {
    const r = Math.floor(Math.random() * 16);
    return (c === 'x' ? r : (r & 0x3) | 0x8).toString(16);
  });
}

export function getVisitorId(): string {
  try {
    const stored = localStorage.getItem(VISITOR_KEY);
    if (stored) return stored;
    const id = uuidV4();
    localStorage.setItem(VISITOR_KEY, id);
    return id;
  } catch {
    // Storage blocked: keep one id in memory for this page session.
    memoryVisitorId ??= uuidV4();
    return memoryVisitorId;
  }
}

// Empty (or unset) base URL = same origin as the page. In local dev Vite proxies /api (see vite.config.ts).
export const api = axios.create({
  baseURL: import.meta.env.VITE_API_BASE_URL ?? '',
  timeout: 60000,
});

// Every request to /api/* carries the visitor id. This is the only place it is added.
api.interceptors.request.use((config) => {
  config.headers.set('X-Visitor-Id', getVisitorId());
  return config;
});

export const ENDPOINTS = {
  predict: import.meta.env.VITE_PREDICT_PATH ?? '/api/predict',
  model: import.meta.env.VITE_MODEL_PATH ?? '/api/model',
  performance: import.meta.env.VITE_PERFORMANCE_PATH ?? '/api/performance',
  stats: import.meta.env.VITE_STATS_PATH ?? '/api/stats',
  drift: import.meta.env.VITE_DRIFT_PATH ?? '/api/drift',
  history: import.meta.env.VITE_HISTORY_PATH ?? '/api/history',
};

export function errorMessage(e: unknown): string {
  if (axios.isAxiosError(e)) {
    if (e.code === 'ERR_CANCELED') return 'Analysis cancelled.';
    if (!e.response) return 'Cannot reach the VoxTrace API. Check that the backend is running.';
    const detail = (e.response.data as { detail?: unknown } | undefined)?.detail;
    if (typeof detail === 'string') return detail;
    return `Request failed (${e.response.status}).`;
  }
  return e instanceof Error ? e.message : 'Something went wrong.';
}
