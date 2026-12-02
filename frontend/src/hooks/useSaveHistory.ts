import { useCallback, useState } from 'react';

const KEY = 'vt-save-history';

// "Save this recording to my history". Default on. Only this boolean is stored (localStorage may be blocked).
export function useSaveHistory() {
  const [save, setSave] = useState<boolean>(() => {
    try { return localStorage.getItem(KEY) !== 'false'; } catch { return true; }
  });
  const update = useCallback((value: boolean) => {
    setSave(value);
    try { localStorage.setItem(KEY, String(value)); } catch { /* storage unavailable */ }
  }, []);
  return [save, update] as const;
}
