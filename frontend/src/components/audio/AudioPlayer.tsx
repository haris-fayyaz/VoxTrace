import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from 'react';
import { Headphones, Pause, Play, X } from 'lucide-react';
import WaveSurfer from 'wavesurfer.js';
import type { SelectedAudio } from '../../types/audio';
import { fmtBytes, fmtTime } from '../../utils/format';

interface Props {
  audio: SelectedAudio | null;
  scanning: boolean;
  onReady: (duration: number, peaks: number[]) => void;
  onError: (message: string) => void;
  onClear: () => void;
  /** Called about four times a second with the current playback time (seconds). */
  onTime?: (seconds: number) => void;
}

export interface PlayerHandle { seekTo: (seconds: number) => void }

// 0-1 loudness per slice, computed from the decoded audio (real data, used by the result card).
function computePeaks(w: WaveSurfer, bins = 34): number[] {
  const data = w.getDecodedData();
  if (!data) return [];
  const ch = data.getChannelData(0);
  const size = Math.max(1, Math.floor(ch.length / bins));
  const out: number[] = [];
  for (let b = 0; b < bins; b++) {
    let sum = 0;
    for (let i = b * size; i < Math.min(ch.length, (b + 1) * size); i++) sum += ch[i] * ch[i];
    out.push(Math.sqrt(sum / size));
  }
  const mx = Math.max(...out) || 1;
  return out.map((p) => p / mx);
}

const AudioPlayer = forwardRef<PlayerHandle, Props>(function AudioPlayer({ audio, scanning, onReady, onError, onClear, onTime }, handle) {
  const container = useRef<HTMLDivElement>(null);
  const ws = useRef<WaveSurfer | null>(null);
  const [playing, setPlaying] = useState(false);
  const [time, setTime] = useState(0);
  const [dur, setDur] = useState(0);
  const lastEmit = useRef(0);
  const onTimeRef = useRef(onTime);
  onTimeRef.current = onTime;

  useImperativeHandle(handle, () => ({
    seekTo: (seconds: number) => {
      const w = ws.current;
      const total = w?.getDuration() ?? 0;
      if (w && total > 0) w.setTime(Math.max(0, Math.min(seconds, total)));
    },
  }), []);

  useEffect(() => {
    if (!audio || !container.current) return;
    let cancelled = false;
    const w = WaveSurfer.create({
      container: container.current,
      waveColor: ['#A78BFA', '#7C9BFF'],
      progressColor: ['#8B3FF0', '#3B6CF5'],
      height: 72,
      barWidth: 2,
      barGap: 2,
      barRadius: 2,
      cursorWidth: 0,
      normalize: true,
    });
    ws.current = w;
    setPlaying(false); setTime(0); setDur(0);
    lastEmit.current = 0;
    onTimeRef.current?.(0);
    w.on('ready', (d) => { if (!cancelled) { setDur(d); onReady(d, computePeaks(w)); } });
    w.on('timeupdate', (t) => {
      setTime(t);
      if (Math.abs(t - lastEmit.current) >= 0.25 || t === 0) { lastEmit.current = t; onTimeRef.current?.(t); }
    });
    w.on('play', () => setPlaying(true));
    w.on('pause', () => setPlaying(false));
    w.on('finish', () => setPlaying(false));
    w.on('error', () => { if (!cancelled) onError('This audio file could not be decoded.'); });
    w.loadBlob(audio.file).catch(() => { if (!cancelled) onError('This audio file could not be decoded.'); });
    return () => { cancelled = true; w.destroy(); ws.current = null; };
  }, [audio?.file, onReady, onError]);

  const ratio = dur ? Math.min(1, time / dur) : 0;
  const seek = (e: React.MouseEvent<HTMLDivElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    ws.current?.seekTo(Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)));
  };

  return (
    <div className="player">
      <div className="p-head">
        <button className="p-play" onClick={() => ws.current?.playPause()} disabled={!audio || dur === 0} aria-label={playing ? 'Pause' : 'Play'}>
          {playing ? <Pause className="i" fill="currentColor" /> : <Play className="i" fill="currentColor" />}
        </button>
        <div className="meta">
          <b>{audio ? audio.file.name : 'No audio loaded'}</b>
          <em>{audio ? `• ${dur ? fmtTime(dur) : '…'} · ${fmtBytes(audio.file.size)}` : '• Upload or record to see the waveform'}</em>
        </div>
        {audio
          ? <button className="p-hp" onClick={onClear} aria-label="Remove audio"><X className="i" /></button>
          : <span className="p-hp"><Headphones className="i" /></span>}
      </div>

      <div className="p-wave">
        {audio ? <div ref={container} style={{ height: 72 }} /> : <div className="flat" />}
        {scanning && <div className="scan" aria-hidden />}
      </div>

      <div className="p-row">
        <div className="p-track" onClick={seek} role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(ratio * 100)} aria-label="Playback position">
          <b style={{ width: `${ratio * 100}%` }} /><u style={{ left: `${ratio * 100}%` }} />
        </div>
        <div className="p-time">{fmtTime(time)} / {fmtTime(dur)}</div>
      </div>
    </div>
  );
});

export default AudioPlayer;
