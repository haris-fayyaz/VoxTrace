import { useEffect, useRef, useState } from 'react';
import { ChevronDown } from 'lucide-react';
import { dur, ease, gsap, MOTION } from '../../animations/animationConfig';
import type { HistoryItem } from '../../types/history';
import ConfidenceInfo from '../ui/ConfidenceInfo';
import ConfirmAction from '../ui/ConfirmAction';
import SegmentTimeline from './SegmentTimeline';

function expiresIn(expires: string): string {
  const ms = new Date(expires).getTime() - Date.now();
  if (Number.isNaN(ms)) return '';
  const days = Math.ceil(ms / 86400000);
  if (days <= 0) return 'Expires today';
  return `Expires in ${days} ${days === 1 ? 'day' : 'days'}`;
}

interface Props {
  item: HistoryItem;
  /** True in mock mode: there is no audio to play. */
  demo: boolean;
  onDelete: (id: string) => void;
  /** Refetch the list (gives fresh audio links). */
  onRefresh: () => void;
}

export default function HistoryCard({ item, demo, onDelete, onRefresh }: Props) {
  const good = item.prediction === 'bona_fide';
  const flagged = item.windows.filter((w) => w.prediction === 'spoof').length;
  const audio = useRef<HTMLAudioElement>(null);
  const panel = useRef<HTMLDivElement>(null);
  const first = useRef(true);
  const [expired, setExpired] = useState(false);
  const [time, setTime] = useState(0);
  const [open, setOpen] = useState(false);
  const [seen, setSeen] = useState(false);
  const created = new Date(item.created_at);

  // A refetch brings a fresh link, so clear the "expired" state when the link changes.
  useEffect(() => { setExpired(false); }, [item.audio_url]);

  useEffect(() => {
    if (first.current) { first.current = false; return; }
    if (panel.current) gsap.to(panel.current, { height: open ? 'auto' : 0, opacity: open ? 1 : 0, duration: dur(MOTION.base), ease: ease.out });
  }, [open]);

  const seek = (seconds: number) => {
    if (audio.current && item.audio_url && !expired) audio.current.currentTime = seconds;
  };
  const panelId = `hc-panel-${item.id}`;

  return (
    <article className="card hc reveal">
      <header className="hc-head">
        <div className="hc-file">
          <b title={item.filename}>{item.filename}</b>
          <span>{Number.isNaN(created.getTime()) ? item.created_at : created.toLocaleString()} · {expiresIn(item.expires_at)}</span>
        </div>
        <ConfirmAction label="Delete" prompt="Delete this recording?" confirmLabel="Yes, delete" onConfirm={() => onDelete(item.id)} />
      </header>

      <div className="hc-verdict">
        <h2>{good ? 'Real Human Voice' : 'AI-Generated Voice Detected'}</h2>
        <span className={`hc-tag${good ? '' : ' bad'}`}>{good ? 'Bona fide' : 'Spoof'}</span>
      </div>

      <dl className="hc-stats">
        <div><dt>Confidence <ConfidenceInfo id={`conf-tip-${item.id}`} /></dt><dd>{(item.confidence * 100).toFixed(1)}%</dd></div>
        <div><dt>Analysed duration</dt><dd>{item.analysed_seconds.toFixed(1)} s{item.truncated ? ' (first 60 s)' : ''}</dd></div>
        <div><dt>Segments flagged</dt><dd>{flagged} of {item.windows.length}</dd></div>
        <div><dt>Model version</dt><dd>{item.model_version}</dd></div>
      </dl>

      <div className="hc-audio">
        {!item.audio_url ? (
          <p className="hc-note">{demo ? 'Audio not available in demo mode' : 'Audio not available.'}</p>
        ) : expired ? (
          <div className="hc-expired" role="alert">
            <span>This link expired. Refresh the list.</span>
            <button type="button" className="pill" onClick={onRefresh}>Refresh</button>
          </div>
        ) : (
          <audio
            ref={audio}
            controls
            preload="none"
            src={item.audio_url}
            aria-label={`Play ${item.filename}`}
            onError={() => setExpired(true)}
            onTimeUpdate={(e) => setTime(e.currentTarget.currentTime)}
          />
        )}
      </div>

      <button type="button" className="pill" aria-expanded={open} aria-controls={panelId} onClick={() => { setSeen(true); setOpen((o) => !o); }}>
        Segment Timeline <ChevronDown className={`i${open ? ' up' : ''}`} />
      </button>
      <div ref={panel} id={panelId} className="hc-panel" aria-hidden={!open}>
        {seen && (
          <SegmentTimeline windows={item.windows} threshold={item.decision_threshold} analysedSeconds={item.analysed_seconds} currentTime={time} onSeek={seek} />
        )}
      </div>
    </article>
  );
}
