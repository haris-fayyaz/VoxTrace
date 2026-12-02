import { useEffect, useRef, type MutableRefObject } from 'react';
import { Square } from 'lucide-react';
import { gsap, prefersReducedMotion } from '../../animations/animationConfig';
import { fmtTime } from '../../utils/format';

interface Props { analyser: MutableRefObject<AnalyserNode | null>; seconds: number; onStop: () => void }

export default function AudioRecorder({ analyser, seconds, onStop }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const dot = useRef<HTMLElement>(null);

  // Live, microphone-reactive bars drawn from the Web Audio analyser.
  useEffect(() => {
    const c = canvas.current;
    const g = c?.getContext('2d');
    if (!c || !g) return;
    const data = new Uint8Array(128);
    let raf = 0;
    const draw = () => {
      g.clearRect(0, 0, c.width, c.height);
      analyser.current?.getByteFrequencyData(data);
      const n = 36;
      const bw = c.width / n;
      const grad = g.createLinearGradient(0, 0, c.width, 0);
      grad.addColorStop(0, '#8B4FF5');
      grad.addColorStop(1, '#35C9F4');
      g.fillStyle = grad;
      for (let i = 0; i < n; i++) {
        const v = (data[i * 2] || 0) / 255;
        const h = Math.max(6, v * c.height);
        g.fillRect(i * bw + 2, (c.height - h) / 2, bw - 5, h);
      }
      raf = requestAnimationFrame(draw);
    };
    draw();
    return () => cancelAnimationFrame(raf);
  }, [analyser]);

  useEffect(() => {
    if (prefersReducedMotion() || !dot.current) return;
    const t = gsap.to(dot.current, { scale: 1.7, opacity: 0.4, duration: 0.7, repeat: -1, yoyo: true, ease: 'sine.inOut' });
    return () => { t.kill(); };
  }, []);

  return (
    <div className="drop rec-mode" role="status" aria-live="polite">
      <div className="rt"><i ref={dot} /> Recording… <span>{fmtTime(seconds)}</span></div>
      <canvas ref={canvas} width={400} height={90} aria-label="Live microphone level" />
      <button className="pill" data-magnetic onClick={onStop}><Square className="i" fill="currentColor" /> Stop &amp; use recording</button>
    </div>
  );
}
