import { api, ENDPOINTS, USE_MOCK } from './api';
import { mockAnalyze } from './mockService';
import type { AnalysisResult, PredictionResponse } from '../types/prediction';

// POST /api/predict, multipart/form-data: field "file" and field "save_history" ("true" or "false").
export async function analyzeAudio(file: File, saveHistory: boolean, signal?: AbortSignal): Promise<AnalysisResult> {
  if (USE_MOCK) return mockAnalyze(file, saveHistory, signal);
  const form = new FormData();
  form.append('file', file, file.name);
  form.append('save_history', saveHistory ? 'true' : 'false');
  const { data } = await api.post<PredictionResponse>(ENDPOINTS.predict, form, { signal });
  return { ...data, isDemo: false };
}
