import { useMemo, type CSSProperties } from 'react';

interface Props { className: string; count: number; max: number; hue: (t: number) => number; skew?: number }

// Decorative hero waveform. Bars are animated by one GSAP ticker (see heroWaves), not by real audio.
export default function HeroWaveform({ className, count, max, hue, skew = 1 }: Props) {
  const bars = useMemo(() => Array.from({ length: count }, (_, i) => {
    const t = i / (count - 1);
    const env = Math.pow(Math.sin(Math.PI * Math.pow(t, skew)), 1.15);
    return { h: Math.max(5, max * env * (0.45 + 0.55 * Math.random())), c: `hsl(${hue(t)} 88% 62%)`, p: Math.random() * 6.28, s: 2.6 + Math.random() * 2.4 };
  }), [count, max, skew, hue]);
  return (
    <div className={`wave ${className}`} aria-hidden>
      {bars.map((b, i) => <i key={i} data-p={b.p} data-s={b.s} style={{ background: b.c, '--h': `${b.h}px` } as CSSProperties} />)}
    </div>
  );
}
