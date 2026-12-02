import type { ReactNode } from 'react';
import { Loader2, RotateCw } from 'lucide-react';

interface Props { loading: boolean; error: string | null; onRetry: () => void; children: ReactNode }

export default function AsyncState({ loading, error, onRetry, children }: Props) {
  if (loading) {
    return <div role="status" style={{ display: 'flex', gap: 12, alignItems: 'center', padding: '56px 0', color: 'var(--mute)' }}><Loader2 className="i" style={{ animation: 'spin 1s linear infinite', fontSize: 20 }} /> Loading…</div>;
  }
  if (error) {
    return (
      <div className="card" role="alert" style={{ display: 'grid', gap: 10, justifyItems: 'start' }}>
        <b>Could not load this data</b>
        <span style={{ color: 'var(--mute)', fontSize: 14 }}>{error}</span>
        <button className="pill" onClick={onRetry}><RotateCw className="i" /> Try again</button>
      </div>
    );
  }
  return <>{children}</>;
}
