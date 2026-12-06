import { gsap, ScrollTrigger, ease, MOTION } from './animationConfig';

// All functions are meant to run inside gsap.context(...) or return their own cleanup.

/** Entrance: finishes in about 1.1 s. Elements with ongoing transforms are only faded/scaled here. */
export function heroIntro() {
  return gsap
    .timeline({ defaults: { ease: ease.out } })
    .from('.hero-art', { opacity: 0, duration: 0.9, ease: ease.soft }, 0)
    .from('.hero-ribbons', { opacity: 0, duration: 0.8 }, 0.05)
    .from('.hero-copy h1 .w', { yPercent: 115, rotate: 2.5, duration: 0.6, stagger: MOTION.stagger }, 0.05)
    .from('.hero-sub', { y: 16, opacity: 0, duration: MOTION.base }, 0.35)
    .fromTo('.hero-actions > *', { y: 16, opacity: 0 }, { y: 0, opacity: 1, duration: MOTION.base, stagger: 0.07, clearProps: 'opacity' }, 0.42)
    .fromTo('.get-started', { y: -14, opacity: 0 }, { y: 0, opacity: 1, duration: MOTION.base, clearProps: 'opacity' }, 0.4)
    .from('.hero .wave', { opacity: 0, duration: 0.5, stagger: 0.1 }, 0.5)
    .from('.chip, .shield-big', { opacity: 0, scale: 0.92, duration: MOTION.slow, stagger: 0.1 }, 0.55);
}

/** Looping float on the chip and shield, plus scroll-linked parallax on the artwork and copy. */
export function heroAmbient(root: HTMLElement) {
  gsap.to('.chip', { yPercent: -6, duration: 2.2, yoyo: true, repeat: -1, ease: 'sine.inOut' });
  gsap.to('.shield-big', { yPercent: -8, rotate: 2, duration: 2.6, yoyo: true, repeat: -1, ease: 'sine.inOut' });
  gsap.to('.hero-art', { yPercent: 9, ease: 'none', scrollTrigger: { trigger: root, start: 'top top', end: 'bottom top', scrub: 0.3 } });
  gsap.to('.hero-copy', { yPercent: -6, ease: 'none', scrollTrigger: { trigger: root, start: 'top top', end: 'bottom 20%', scrub: 0.3 } });
}

/** Depth-layered mouse parallax. Returns a cleanup function. */
export function heroPointer(root: HTMLElement) {
  const layers: [string, number, number][] = [['.hero-art', -16, -10], ['.chip', 20, 12], ['.shield-big', 26, 16], ['.wave', 10, 0]];
  const setters = layers.flatMap(([sel, dx, dy]) =>
    Array.from(root.querySelectorAll<HTMLElement>(sel)).map((el) => ({
      x: gsap.quickTo(el, 'x', { duration: 0.8, ease: ease.out }),
      y: gsap.quickTo(el, 'y', { duration: 0.8, ease: ease.out }),
      dx, dy,
    })),
  );
  const move = (e: PointerEvent) => {
    const r = root.getBoundingClientRect();
    const nx = (e.clientX - r.left) / r.width - 0.5;
    const ny = (e.clientY - r.top) / r.height - 0.5;
    setters.forEach((s) => { s.x(nx * s.dx); s.y(ny * s.dy); });
  };
  const leave = () => setters.forEach((s) => { s.x(0); s.y(0); });
  root.addEventListener('pointermove', move, { passive: true });
  root.addEventListener('pointerleave', leave);
  return () => { root.removeEventListener('pointermove', move); root.removeEventListener('pointerleave', leave); };
}

/**
 * Drives every hero waveform bar from ONE gsap ticker (cheap), and makes bars near the cursor swell.
 * Pauses automatically when the hero is off-screen. Returns a cleanup function.
 */
export function heroWaves(root: HTMLElement) {
  const groups = Array.from(root.querySelectorAll<HTMLElement>('.wave')).map((el) => {
    const bars = Array.from(el.querySelectorAll<HTMLElement>('i'));
    return {
      el,
      n: bars.length,
      set: bars.map((b) => gsap.quickSetter(b, 'scaleY') as (v: number) => void),
      ph: bars.map((b) => Number(b.dataset.p) || 0),
      sp: bars.map((b) => Number(b.dataset.s) || 3),
    };
  });
  let mx = -9999, my = -9999, visible = true;
  const move = (e: PointerEvent) => { mx = e.clientX; my = e.clientY; };
  const leave = () => { mx = my = -9999; };
  root.addEventListener('pointermove', move, { passive: true });
  root.addEventListener('pointerleave', leave);
  const st = ScrollTrigger.create({ trigger: root, start: 'top bottom', end: 'bottom top', onToggle: (s) => { visible = s.isActive; } });

  const tick = (time: number) => {
    if (!visible) return;
    for (const g of groups) {
      const r = g.el.getBoundingClientRect();
      const near = Math.abs(my - (r.top + r.height / 2)) < r.height * 0.9 + 40;
      for (let i = 0; i < g.n; i++) {
        let v = 0.3 + 0.7 * (0.5 + 0.5 * Math.sin(time * g.sp[i] + g.ph[i]));
        if (near) {
          const d = (mx - (r.left + ((i + 0.5) / g.n) * r.width)) / (r.width * 0.12);
          v = Math.min(1.12, v + 0.55 * Math.exp(-d * d));
        }
        g.set[i](v);
      }
    }
  };
  gsap.ticker.add(tick);
  return () => {
    gsap.ticker.remove(tick);
    st.kill();
    root.removeEventListener('pointermove', move);
    root.removeEventListener('pointerleave', leave);
  };
}
