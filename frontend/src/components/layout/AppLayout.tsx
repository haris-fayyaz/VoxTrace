import { Suspense, useEffect, useRef } from 'react';
import { NavLink, Outlet, useLocation } from 'react-router-dom';
import { Activity, BarChart3, BookOpen, Cpu, History, Home, Moon, Sun, type LucideIcon } from 'lucide-react';
import { ease, gsap, MOTION, prefersReducedMotion } from '../../animations/animationConfig';
import { useInteractions } from '../../hooks/useInteractions';
import { useTheme } from '../../hooks/useTheme';
import LogoMark from './LogoMark';
import PageBackground from './PageBackground';

const NAV: { to: string; label: string; icon: LucideIcon }[] = [
  { to: '/', label: 'Home', icon: Home },
  { to: '/analytics', label: 'Analytics', icon: BarChart3 },
  { to: '/model-insights', label: 'Model Insights', icon: Cpu },
  { to: '/history', label: 'History', icon: History },
  { to: '/monitoring', label: 'Monitoring', icon: Activity },
  { to: '/docs', label: 'Docs', icon: BookOpen },
];

// Must match --side-w in voxtrace.css. DESIGN_W is the stage width the layout is authored at.
const SIDE_W = 204;
const DESIGN_W = 1494;

export default function AppLayout() {
  const { dark, toggle } = useTheme();
  const { pathname } = useLocation();
  const root = useRef<HTMLDivElement>(null);
  const nav = useRef<HTMLElement>(null);
  const first = useRef(true);

  useInteractions();

  useEffect(() => { window.scrollTo(0, 0); }, [pathname]);

  // Desktop scaling: the design is authored at 1672px wide; scale it to the available width.
  useEffect(() => {
    const set = () => {
      const w = document.documentElement.clientWidth;
      const z = w >= 1180 ? Math.min(1.4, Math.max(0.74, (w - SIDE_W) / DESIGN_W)) : 1;
      document.documentElement.style.setProperty('--zoom', String(z));
    };
    set();
    window.addEventListener('resize', set);
    return () => window.removeEventListener('resize', set);
  }, []);

  // Sidebar entrance + living logo (once)
  useEffect(() => {
    if (prefersReducedMotion() || !root.current) return;
    const ctx = gsap.context(() => {
      gsap.from('.side', { x: -40, opacity: 0, duration: MOTION.slow, ease: ease.out });
      gsap.from('.side-nav a', { x: -14, opacity: 0, duration: MOTION.base, stagger: MOTION.stagger, delay: 0.15, ease: ease.out });
      gsap.utils.toArray<SVGElement>('.logo-bar').forEach((b) =>
        gsap.to(b, { scaleY: gsap.utils.random(0.55, 1.12), duration: gsap.utils.random(0.4, 0.7), repeat: -1, yoyo: true, ease: 'sine.inOut' }).progress(Math.random()));
    }, root);
    return () => ctx.revert();
  }, []);

  // One sliding highlight for the active item and one that follows the hovered item.
  useEffect(() => {
    const el = nav.current;
    if (!el) return;
    const ind = el.querySelector<HTMLElement>('.nav-ind');
    const hov = el.querySelector<HTMLElement>('.nav-hov');
    const links = Array.from(el.querySelectorAll<HTMLAnchorElement>('a'));
    if (!ind || !hov) return;
    const active = links.find((l) => l.getAttribute('aria-current') === 'page') ?? links[0];
    const animate = !prefersReducedMotion();
    gsap.to(ind, { y: active.offsetTop, duration: animate && !first.current ? 0.34 : 0, ease: ease.out });
    first.current = false;
    let seen = false;
    const enter = (l: HTMLElement) => () => {
      gsap.to(hov, { y: l.offsetTop, duration: animate && seen ? 0.2 : 0, ease: ease.out });
      seen = true;
    };
    const leave = () => { seen = false; };
    const handlers = links.map((l) => { const h = enter(l); l.addEventListener('mouseenter', h); return h; });
    el.addEventListener('mouseleave', leave);
    return () => {
      links.forEach((l, i) => l.removeEventListener('mouseenter', handlers[i]));
      el.removeEventListener('mouseleave', leave);
    };
  }, [pathname]);

  // Page transition on route change
  const firstPage = useRef(true);
  useEffect(() => {
    if (firstPage.current) { firstPage.current = false; return; }
    if (prefersReducedMotion()) return;
    const t = gsap.fromTo('.outlet', { opacity: 0, y: 12 }, { opacity: 1, y: 0, duration: 0.28, ease: ease.out, clearProps: 'transform,opacity' });
        return () => { t.kill(); gsap.set('.outlet', { clearProps: 'transform,opacity' }); };
  }, [pathname]);

  return (
    <div ref={root}>
      <PageBackground />
      <aside className="side">
        <div className="side-logo"><LogoMark /><span>VoxTrace</span></div>
        <nav className="side-nav" aria-label="Main" ref={nav}>
          <span className="nav-ind" aria-hidden />
          <span className="nav-hov" aria-hidden />
          {NAV.map(({ to, label, icon: Icon }) => (
            <NavLink key={to} to={to} end={to === '/'}><Icon className="i" /><span>{label}</span></NavLink>
          ))}
        </nav>
        <button className="theme-toggle" onClick={toggle} aria-label={dark ? 'Switch to light theme' : 'Switch to dark theme'} aria-pressed={dark}>
          <span><Sun className="i" /></span><span><Moon className="i" /></span>
        </button>
      </aside>
      <main className="main">
        <div className="stage">
          <div className="outlet">
            <Suspense fallback={<div className="page" role="status" aria-live="polite" style={{ color: 'var(--mute)' }}>Loading…</div>}><Outlet /></Suspense>
          </div>
          <footer className="foot">VoxTrace gives a model estimate of audio authenticity. It does not identify speakers or prove who created a voice.</footer>
        </div>
      </main>
    </div>
  );
}
