import { api, ENDPOINTS, USE_MOCK } from './api';
import { mockAnalyze } from './mockService';
import type { AnalysisResult, PredictionResponse } from '../types/prediction';

// Sends the audio as multipart/form-data in a field called "file".
// ADAPT the field name / path to the real FastAPI route if they differ.
export async function analyzeAudio(file: File, signal?: AbortSignal): Promise<AnalysisResult> {
  if (USE_MOCK) return mockAnalyze(signal);
  const form = new FormData();
  form.append('file', file, file.name);
  const { data } = await api.post<PredictionResponse>(ENDPOINTS.predict, form, { signal });
  return { ...data, isDemo: false };
}
