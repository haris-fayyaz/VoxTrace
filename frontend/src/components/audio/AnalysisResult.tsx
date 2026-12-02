import { useEffect, useRef, useState } from 'react';
import { AlertTriangle, Check, ChevronDown, RotateCw, ShieldAlert } from 'lucide-react';
import { dur, ease, gsap, MOTION, prefersReducedMotion } from '../../animations/animationConfig';
import type { AnalysisStatus, SelectedAudio } from '../../types/audio';
import type { AnalysisResult as Result } from '../../types/prediction';
import { fmtBytes, fmtTime } from '../../utils/format';

// Ring: 252-degree sweep, open at the bottom (r = 60 in a 140 viewBox).
const C = 2 * Math.PI * 60;
const TRACK = C * 0.7;

interface Props { status: AnalysisStatus; result: Result | null; error: string | null; audio: SelectedAudio | null; onRetry: () => void }

export default function AnalysisResult({ status, result, error, audio, onRetry }: Props) {
  const done = status === 'COMPLETED' && result ? result : null;
  const cls = done ? (done.prediction === 'bona_fide' ? 'ok' : 'bad') : status === 'ANALYZING' ? 'busy' : 'idle';
  return (
    <div className={`res ${cls}`} aria-live="polite">
      {status === 'ANALYZING' && <Busy />}
      {done && <Done key={`${done.prediction}-${done.confidence}-${done.inference_time_ms ?? ''}`} result={done} audio={audio} />}
      {status === 'ERROR' && <Failed message={error} canRetry={!!audio?.duration} onRetry={onRetry} />}
      {!done && status !== 'ANALYZING' && status !== 'ERROR' && <Empty status={status} />}
    </div>
  );
}

function Empty({ status }: { status: AnalysisStatus }) {
  const text = status === 'IDLE' ? 'Your result will appear here.'
    : status === 'FILE_SELECTED' ? 'Preparing your audio…'
    : 'Ready. Select Analyze Audio to classify this recording.';
  return (
    <div className="res-empty">
      <div className="ghost">
        <svg viewBox="0 0 140 140" aria-hidden><circle cx="70" cy="70" r="60" strokeDasharray="5 9" /></svg>
        <i><Check className="i" /></i>
      </div>
      <p style={{ margin: 0, maxWidth: 230 }}>{text}</p>
    </div>
  );
}

function Busy() {
  return (
    <div className="res-empty" role="status">
      <div className="res-scan" aria-hidden />
      <div className="res-wave" style={{ flex: 'none', width: 120, height: 60, marginLeft: 0 }} aria-hidden>
        {Array.from({ length: 14 }, (_, i) => <i key={i} style={{ '--h': `${18 + ((i * 17) % 38)}px`, '--t': '0.8s', '--d': `${-i * 0.07}s` } as React.CSSProperties} />)}
      </div>
      <b style={{ color: 'var(--ink)', fontSize: 17 }}>Analyzing audio…</b>
      <span style={{ fontSize: 13 }}>Examining the recording for synthetic or manipulated speech.</span>
    </div>
  );
}

function Failed({ message, canRetry, onRetry }: { message: string | null; canRetry: boolean; onRetry: () => void }) {
  return (
    <div className="res-err" role="alert">
      <AlertTriangle className="i" style={{ fontSize: 40, color: '#F59E0B' }} />
      <b>Analysis failed</b>
      <span style={{ fontSize: 13, color: 'var(--mute)', maxWidth: 250 }}>{message ?? 'Something went wrong.'}</span>
      {canRetry && <button className="pill" onClick={onRetry}><RotateCw className="i" /> Try again</button>}
    </div>
  );
}

function Done({ result, audio }: { result: Result; audio: SelectedAudio | null }) {
  const good = result.prediction === 'bona_fide';
  const conf = result.confidence > 1 ? result.confidence / 100 : result.confidence;
  const root = useRef<HTMLDivElement>(null);
  const num = useRef<HTMLElement>(null);
  const ring = useRef<SVGCircleElement>(null);
  const list = useRef<HTMLDListElement>(null);
  const first = useRef(true);
  const [open, setOpen] = useState(false);

  useEffect(() => {
    const pct = Math.max(0, Math.min(1, conf)) * 100;
    const set = (v: number) => {
      if (num.current) num.current.textContent = `${v.toFixed(1)}%`;
      if (ring.current) ring.current.setAttribute('stroke-dasharray', `${(TRACK * v) / 100} ${C}`);
    };
    if (prefersReducedMotion()) { set(pct); return; }
    const ctx = gsap.context(() => {
      gsap.from('.res-top', { y: 14, opacity: 0, duration: MOTION.base, ease: ease.out });
      gsap.from('.badge', { scale: 0.4, rotate: -18, duration: 0.45, ease: 'back.out(2.2)' });
      gsap.from('.res-mid, .det', { opacity: 0, y: 12, duration: MOTION.base, delay: 0.1, stagger: 0.06, ease: ease.out });
      const o = { v: 0 };
      set(0);
      gsap.to(o, { v: pct, duration: 1.1, delay: 0.15, ease: ease.soft, onUpdate: () => set(o.v) });
    }, root);
    return () => ctx.revert();
  }, [conf]);

  useEffect(() => {
    const el = list.current;
    if (!el) return;
    if (first.current) { first.current = false; return; }
    gsap.to(el, { height: open ? 'auto' : 0, opacity: open ? 1 : 0, duration: dur(MOTION.base), ease: ease.out });
  }, [open]);

  const rows: [string, string][] = [
    ['Model', result.model_name ?? 'Not provided'],
    ['Model version', result.model_version ?? 'Not provided'],
    ['Inference time', result.inference_time_ms !== undefined ? `${result.inference_time_ms} ms` : 'Not provided'],
    ['File', audio?.file.name ?? '—'],
    ['Duration', audio?.duration ? fmtTime(audio.duration) : '—'],
    ['Size', audio ? fmtBytes(audio.file.size) : '—'],
  ];
  const peaks = audio?.peaks ?? [];

  return (
    <div ref={root}>
      {result.isDemo && <span className="demo-tag">Demo result</span>}
      <div className="res-top">
        <span className="badge">{good ? <Check className="i" /> : <ShieldAlert className="i" />}</span>
        <div>
          <h3>{good ? 'Bona Fide Voice' : 'Spoof Detected'}</h3>
          <p>{good ? 'This audio appears to be genuine.' : 'This audio shows signs of AI generation or manipulation.'}</p>
        </div>
      </div>

      <div className="res-mid">
        <div className="ring">
          <svg viewBox="0 0 140 140" aria-hidden>
            <defs>
              <linearGradient id="rgOk" x1="0" x2="1"><stop offset="0" stopColor="#09D3A9" /><stop offset="1" stopColor="#1FD0F0" /></linearGradient>
              <linearGradient id="rgBad" x1="0" x2="1"><stop offset="0" stopColor="#FF8095" /><stop offset="1" stopColor="#E65C75" /></linearGradient>
            </defs>
            <circle cx="70" cy="70" r="60" stroke={good ? 'rgba(10,180,150,.18)' : 'rgba(230,92,117,.2)'} strokeDasharray={`${TRACK} ${C}`} />
            <circle ref={ring} cx="70" cy="70" r="60" stroke={good ? 'url(#rgOk)' : 'url(#rgBad)'} strokeDasharray={`0 ${C}`} style={{ filter: `drop-shadow(0 0 6px ${good ? 'rgba(20,210,170,.6)' : 'rgba(230,92,117,.55)'})` }} />
          </svg>
          <div className="v"><b ref={num}>0.0%</b><span>Confidence</span></div>
        </div>
        {peaks.length > 0 && (
          <div className="res-wave" aria-hidden>
            {peaks.map((p, i) => <i key={i} style={{ '--h': `${Math.max(4, p * 78)}px`, '--t': `${0.9 + (i % 5) * 0.12}s`, '--d': `${-i * 0.05}s` } as React.CSSProperties} />)}
          </div>
        )}
      </div>

      <div className={`det${open ? ' open' : ''}`}>
        <dl className="det-list" ref={list} aria-hidden={!open}>
          {rows.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}
        </dl>
        <button onClick={() => setOpen((o) => !o)} aria-expanded={open}>Analysis Details <ChevronDown className="i" /></button>
      </div>
    </div>
  );
}
