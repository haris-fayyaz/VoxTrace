import { useEffect, useRef } from 'react';
import { ArrowRight, AudioLines, Play } from 'lucide-react';
import { gsap, prefersReducedMotion } from '../../animations/animationConfig';
import { heroAmbient, heroIntro, heroPointer, heroWaves } from '../../animations/heroAnimations';
import { scrollToWorkspace } from '../../utils/scroll';
import HeroWaveform from './HeroWaveform';

const hueBig = (t: number) => 200 + 105 * t;
const hueSmall = (t: number) => 285 - 95 * t;

function Shield({ className, fill }: { className?: string; fill: string }) {
  return (
    <svg className={className} viewBox="0 0 100 116" aria-hidden>
      <defs><linearGradient id="sg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stopColor="#fff" stopOpacity=".95" /><stop offset="1" stopColor="#9FB0FF" stopOpacity=".55" /></linearGradient></defs>
      <path d="M50 4L92 20v36c0 28-18 48-42 58C26 104 8 84 8 56V20z" fill={fill} stroke={fill === 'url(#sg)' ? '#fff' : 'none'} strokeWidth="3" />
      <path d="M30 58l14 14 28-30" fill="none" stroke="#fff" strokeWidth={fill === 'url(#sg)' ? 9 : 10} strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

export default function HeroSection({ onDemo }: { onDemo: () => void }) {
  const root = useRef<HTMLElement>(null);

  useEffect(() => {
    const el = root.current;
    if (!el || prefersReducedMotion()) return;
    const ctx = gsap.context(() => { heroIntro(); heroAmbient(el); }, el);
    const offPointer = heroPointer(el);
    const offWaves = heroWaves(el);
    return () => { offWaves(); offPointer(); ctx.revert(); };
  }, []);

  return (
    <section ref={root} className="hero" data-spot>
      <div className="hero-art" aria-hidden><div className="hero-art-in" /></div>
      <svg className="hero-ribbons" viewBox="0 0 860 150" preserveAspectRatio="none" aria-hidden>
        <defs>
          <linearGradient id="hrA" x1="0" x2="1"><stop offset="0" stopColor="#8B6CF5" /><stop offset="1" stopColor="#A9C2FF" stopOpacity="0" /></linearGradient>
          <linearGradient id="hrB" x1="0" x2="1"><stop offset="0" stopColor="#5F8DF7" /><stop offset="1" stopColor="#B8D2FF" stopOpacity="0" /></linearGradient>
        </defs>
        <path d="M-20 100C90 40 210 120 340 95S600 70 860 120V150H-20Z" fill="url(#hrA)" opacity=".7" />
        <path d="M-20 125C120 85 230 150 380 125S640 100 860 140V150H-20Z" fill="url(#hrB)" opacity=".7" />
      </svg>

      <button className="get-started" data-magnetic onClick={scrollToWorkspace}>Get Started <ArrowRight className="i" /></button>

      <div className="hero-copy">
        <h1>
          <span className="ln"><span className="w">Know</span><span className="w">What’s</span></span>
          <span className="ln"><span className="w">Behind</span><span className="w">the</span><span className="w voice">Voice.</span></span>
        </h1>
        <p className="hero-sub">Analyze audio recordings to identify genuine{' '}<br />human speech and AI-generated or manipulated voices.</p>
        <div className="hero-actions">
          <button className="btn-analyze" data-magnetic onClick={scrollToWorkspace}><AudioLines className="i" /> Analyze Audio <ArrowRight className="i" /></button>
          <span className="vdiv" aria-hidden />
          <button className="btn-demo" data-magnetic onClick={onDemo}><span className="pc"><Play className="i" fill="currentColor" /></span> Watch Demo</button>
        </div>
      </div>

      <HeroWaveform className="wave-sm" count={22} max={104} hue={hueSmall} />
      <HeroWaveform className="wave-lg" count={40} max={176} hue={hueBig} skew={0.8} />
      <Shield className="shield-big" fill="url(#sg)" />
      <div className="chip"><Shield fill="#3B82F6" /><span>Detect. Verify.<br />Stay Secure.</span></div>
    </section>
  );
}
