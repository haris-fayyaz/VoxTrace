/// <reference types="vite/client" />
interface ImportMetaEnv {
  readonly VITE_USE_MOCK?: string;
  readonly VITE_MOCK_DRIFT?: string;
  readonly VITE_API_BASE_URL?: string;
  readonly VITE_PREDICT_PATH?: string;
  readonly VITE_MODEL_PATH?: string;
  readonly VITE_PERFORMANCE_PATH?: string;
  readonly VITE_STATS_PATH?: string;
  readonly VITE_DRIFT_PATH?: string;
  readonly VITE_HISTORY_PATH?: string;
}
interface ImportMeta { readonly env: ImportMetaEnv }
