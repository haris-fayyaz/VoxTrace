import { useCallback, useEffect, useState } from 'react';
import { errorMessage } from '../services/api';

// `fn` must be a stable reference (a module-level function).
export function useLoad<T>(fn: () => Promise<T>) {
  const [data, setData] = useState<T | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const run = useCallback(() => {
    setLoading(true);
    setError(null);
    fn().then(setData).catch((e) => setError(errorMessage(e))).finally(() => setLoading(false));
  }, [fn]);

  useEffect(() => { run(); }, [run]);
  return { data, loading, error, reload: run };
}
