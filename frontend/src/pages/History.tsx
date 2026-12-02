import { useCallback, useEffect, useRef, useState } from 'react';
import { RotateCw } from 'lucide-react';
import { toast } from 'sonner';
import HistoryCard from '../components/audio/HistoryCard';
import ConfirmAction from '../components/ui/ConfirmAction';
import DemoBanner from '../components/ui/DemoBanner';
import PageHeader from '../components/ui/PageHeader';
import { useReveal } from '../hooks/useReveal';
import { errorMessage } from '../services/api';
import { deleteAllHistory, deleteHistoryItem, listHistory } from '../services/historyService';
import type { HistoryItem } from '../types/history';

const PAGE = 20;
const MAX = 100; // the API's limit cap

export default function History() {
  const [items, setItems] = useState<HistoryItem[]>([]);
  const [total, setTotal] = useState(0);
  const [retention, setRetention] = useState<number | null>(null);
  const [demo, setDemo] = useState(false);
  const [loading, setLoading] = useState(true);
  const [loadingMore, setLoadingMore] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const ref = useReveal<HTMLDivElement>('.reveal', [loading]);
  const count = useRef(0);
  count.current = items.length;

  const load = useCallback(async (limit: number) => {
    setLoading(true);
    setError(null);
    try {
      const r = await listHistory(limit, 0);
      setItems(r.data.items);
      setTotal(r.data.total);
      setRetention(r.data.retention_days);
      setDemo(r.isDemo);
    } catch (e) {
      setError(errorMessage(e));
      if (count.current > 0) toast.error(errorMessage(e));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => { void load(PAGE); }, [load]);

  // Refetch what is on screen (gives fresh audio links).
  const refresh = useCallback(() => load(Math.min(MAX, Math.max(PAGE, count.current))), [load]);

  const loadMore = async () => {
    setLoadingMore(true);
    try {
      const r = await listHistory(PAGE, items.length);
      setItems((cur) => {
        const seen = new Set(cur.map((i) => i.id));
        return [...cur, ...r.data.items.filter((i) => !seen.has(i.id))];
      });
      setTotal(r.data.total);
    } catch (e) {
      toast.error(errorMessage(e));
    } finally {
      setLoadingMore(false);
    }
  };

  // Optimistic: remove first, restore if the request fails.
  const remove = async (id: string) => {
    const index = items.findIndex((i) => i.id === id);
    if (index < 0) return;
    const item = items[index];
    setItems((cur) => cur.filter((i) => i.id !== id));
    setTotal((t) => Math.max(0, t - 1));
    try {
      const result = await deleteHistoryItem(id);
      if (result === 'gone') toast.info('That recording was already removed.');
    } catch (e) {
      setItems((cur) => { const next = [...cur]; next.splice(Math.min(index, next.length), 0, item); return next; });
      setTotal((t) => t + 1);
      toast.error(errorMessage(e));
    }
  };

  const removeAll = async () => {
    const snapshot = items;
    const snapshotTotal = total;
    setItems([]);
    setTotal(0);
    try {
      const n = await deleteAllHistory();
      toast.success(n === 1 ? 'Deleted 1 recording' : `Deleted ${n} recordings`);
    } catch (e) {
      setItems(snapshot);
      setTotal(snapshotTotal);
      toast.error(errorMessage(e));
    }
  };

  const days = retention ?? 7;
  const showSkeleton = loading && items.length === 0;

  return (
    <div ref={ref} className="page">
      <PageHeader title="History" subtitle="Recordings you chose to save, with their results." />
      <div className="stack">
        {demo && <DemoBanner />}
        <p className="note">Only recordings saved from this browser appear here. They are deleted automatically after {days} days.</p>

        {error && items.length === 0 && !loading && (
          <div className="card" role="alert" style={{ display: 'grid', gap: 10, justifyItems: 'start' }}>
            <b>Could not load your history</b>
            <span style={{ color: 'var(--mute)', fontSize: 14 }}>{error}</span>
            <button type="button" className="pill" onClick={() => load(PAGE)}><RotateCw className="i" /> Try again</button>
          </div>
        )}

        {showSkeleton && (
          <div aria-busy="true" aria-live="polite" className="stack">
            <span className="sr">Loading your history</span>
            {[0, 1, 2].map((n) => <div key={n} className="card hc skel-card"><i className="skel" style={{ width: '40%' }} /><i className="skel" style={{ width: '65%' }} /><i className="skel" style={{ width: '100%', height: 40 }} /></div>)}
          </div>
        )}

        {!showSkeleton && !error && items.length === 0 && (
          <div className="empty-state reveal" role="status">
            <b>No saved recordings yet</b>
            <p>No saved recordings yet. Analyze a recording with saving turned on.</p>
          </div>
        )}

        {items.length > 0 && (
          <>
            <div className="hist-bar reveal">
              <span aria-live="polite">{total} saved {total === 1 ? 'recording' : 'recordings'}</span>
              <ConfirmAction label="Delete all" prompt="Delete all saved recordings?" confirmLabel="Yes, delete all" onConfirm={removeAll} />
            </div>
            {items.map((item) => <HistoryCard key={item.id} item={item} demo={demo} onDelete={remove} onRefresh={refresh} />)}
            {total > items.length && (
              <button type="button" className="pill" style={{ justifySelf: 'center' }} onClick={loadMore} disabled={loadingMore}>
                {loadingMore ? 'Loading…' : 'Load more'}
              </button>
            )}
          </>
        )}
      </div>
    </div>
  );
}
