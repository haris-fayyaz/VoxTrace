import { useEffect } from 'react';
import { gsap, prefersReducedMotion } from '../animations/animationConfig';

/**
 * Global pointer effects via event delegation (works for elements that mount later):
 *  - [data-magnetic]  buttons lean toward the cursor and spring back
 *  - [data-spot], .card  a soft light follows the cursor (CSS vars --mx / --my)
 * Disabled for touch devices and when the user prefers reduced motion.
 */
export function useInteractions() {
  useEffect(() => {
    if (prefersReducedMotion() || window.matchMedia('(pointer: coarse)').matches) return;
    let magnet: HTMLElement | null = null;
    const zoom = () => parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--zoom')) || 1;
    const release = (el: HTMLElement) => gsap.to(el, { x: 0, y: 0, scale: 1, duration: 0.5, ease: 'elastic.out(1,.55)', overwrite: 'auto' });

    const move = (e: PointerEvent) => {
      const t = e.target as Element | null;
      const spot = t?.closest<HTMLElement>('[data-spot], .card');
      if (spot) {
        const r = spot.getBoundingClientRect();
        spot.style.setProperty('--mx', `${((e.clientX - r.left) / r.width) * 100}%`);
        spot.style.setProperty('--my', `${((e.clientY - r.top) / r.height) * 100}%`);
      }
      let m = t?.closest<HTMLElement>('[data-magnetic]') ?? null;
      if (m && (m as HTMLButtonElement).disabled) m = null;
      if (m !== magnet) {
        if (magnet) release(magnet);
        magnet = m;
      }
      if (m) {
        const r = m.getBoundingClientRect();
        const z = zoom();
        const dx = (e.clientX - (r.left + r.width / 2)) / z;
        const dy = (e.clientY - (r.top + r.height / 2)) / z;
        gsap.to(m, { x: dx * 0.22, y: dy * 0.3 - 2, scale: 1.03, duration: 0.28, ease: 'power3.out', overwrite: 'auto' });
      }
    };
    const leave = () => { if (magnet) { release(magnet); magnet = null; } };

    document.addEventListener('pointermove', move, { passive: true });
    document.documentElement.addEventListener('pointerleave', leave);
    return () => {
      document.removeEventListener('pointermove', move);
      document.documentElement.removeEventListener('pointerleave', leave);
    };
  }, []);
}
