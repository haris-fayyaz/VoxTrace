/// <reference types="vite/client" />
interface ImportMetaEnv {
  readonly VITE_USE_MOCK?: string;
  readonly VITE_API_BASE_URL?: string;
  readonly VITE_PREDICT_PATH?: string;
  readonly VITE_METRICS_PATH?: string;
  readonly VITE_MODEL_PATH?: string;
  readonly VITE_DRIFT_PATH?: string;
}
interface ImportMeta { readonly env: ImportMetaEnv }
