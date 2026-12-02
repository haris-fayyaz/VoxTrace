import { useCallback, useState } from 'react';

// Light is the default theme. Dark is an optional secondary theme (data-theme="dark" on <html>).
export function useTheme() {
  const [dark, setDark] = useState(() => document.documentElement.dataset.theme === 'dark');
  const toggle = useCallback(() => {
    setDark((d) => {
      const next = !d;
      document.documentElement.dataset.theme = next ? 'dark' : 'light';
      try { localStorage.setItem('vt-theme', next ? 'dark' : 'light'); } catch { /* storage unavailable */ }
      return next;
    });
  }, []);
  return { dark, toggle };
}
