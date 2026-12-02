import axios from 'axios';
import { api, ENDPOINTS, USE_MOCK } from './api';
import { mockHistoryClear, mockHistoryDelete, mockHistoryList } from './mockService';
import type { DeleteAllResponse, HistoryList } from '../types/history';
import type { Demo } from '../types/monitoring';

// GET /api/history?limit=&offset=  (limit default 20, max 100). Newest first.
export async function listHistory(limit = 20, offset = 0): Promise<Demo<HistoryList>> {
  if (USE_MOCK) return { data: mockHistoryList(limit, offset), isDemo: true };
  const { data } = await api.get<HistoryList>(ENDPOINTS.history, { params: { limit, offset } });
  return { data, isDemo: false };
}

/** DELETE /api/history/{id}. Returns "gone" when the API answers 404 (already deleted, expired, or not yours). */
export async function deleteHistoryItem(id: string): Promise<'deleted' | 'gone'> {
  if (USE_MOCK) return mockHistoryDelete(id) ? 'deleted' : 'gone';
  try {
    await api.delete(`${ENDPOINTS.history}/${encodeURIComponent(id)}`);
    return 'deleted';
  } catch (e) {
    if (axios.isAxiosError(e) && e.response?.status === 404) return 'gone';
    throw e;
  }
}

/** DELETE /api/history. Returns how many entries were deleted. */
export async function deleteAllHistory(): Promise<number> {
  if (USE_MOCK) return mockHistoryClear();
  const { data } = await api.delete<DeleteAllResponse>(ENDPOINTS.history);
  return data.deleted;
}
