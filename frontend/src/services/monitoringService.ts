import { api, ENDPOINTS, USE_MOCK } from './api';
import { MOCK_DRIFT, MOCK_MODEL, MOCK_PERFORMANCE, MOCK_STATS } from './mockService';
import type { Demo, DriftStatus, ModelInfo, PerformanceResponse, StatsResponse } from '../types/monitoring';

// Each function returns real data, or clearly flagged demo data when VITE_USE_MOCK=true.
export async function getPerformance(): Promise<Demo<PerformanceResponse>> {
  if (USE_MOCK) return { data: MOCK_PERFORMANCE, isDemo: true };
  const { data } = await api.get<PerformanceResponse>(ENDPOINTS.performance);
  return { data, isDemo: false };
}

export async function getModelInfo(): Promise<Demo<ModelInfo>> {
  if (USE_MOCK) return { data: MOCK_MODEL, isDemo: true };
  const { data } = await api.get<ModelInfo>(ENDPOINTS.model);
  return { data, isDemo: false };
}

export async function getStats(): Promise<Demo<StatsResponse>> {
  if (USE_MOCK) return { data: MOCK_STATS, isDemo: true };
  const { data } = await api.get<StatsResponse>(ENDPOINTS.stats);
  return { data, isDemo: false };
}

export async function getDrift(): Promise<Demo<DriftStatus>> {
  if (USE_MOCK) return { data: MOCK_DRIFT, isDemo: true };
  const { data } = await api.get<DriftStatus>(ENDPOINTS.drift);
  return { data, isDemo: false };
}
