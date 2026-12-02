import { api, ENDPOINTS, USE_MOCK } from './api';
import { MOCK_DRIFT, MOCK_METRICS, MOCK_MODEL } from './mockService';
import type { Demo, DriftStatus, MetricsPayload, ModelInfo } from '../types/monitoring';

// Each function returns real data, or clearly flagged demo data when VITE_USE_MOCK=true.
export async function getMetrics(): Promise<Demo<MetricsPayload>> {
  if (USE_MOCK) return { data: MOCK_METRICS, isDemo: true };
  const { data } = await api.get<MetricsPayload>(ENDPOINTS.metrics);
  return { data, isDemo: false };
}

export async function getModelInfo(): Promise<Demo<ModelInfo>> {
  if (USE_MOCK) return { data: MOCK_MODEL, isDemo: true };
  const { data } = await api.get<ModelInfo>(ENDPOINTS.model);
  return { data, isDemo: false };
}

export async function getDrift(): Promise<Demo<DriftStatus>> {
  if (USE_MOCK) return { data: MOCK_DRIFT, isDemo: true };
  const { data } = await api.get<DriftStatus>(ENDPOINTS.drift);
  return { data, isDemo: false };
}
