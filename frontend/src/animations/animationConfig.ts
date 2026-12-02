import gsap from 'gsap';
import { ScrollTrigger } from 'gsap/ScrollTrigger';

gsap.registerPlugin(ScrollTrigger);

export { gsap, ScrollTrigger };

// One motion language for the whole app: short, snappy, same easing everywhere.
export const MOTION = { fast: 0.22, base: 0.38, slow: 0.55, stagger: 0.055 } as const;
export const ease = { out: 'power3.out', soft: 'power2.out', inOut: 'power2.inOut', pop: 'back.out(1.8)' } as const;

export const prefersReducedMotion = () =>
  typeof window !== 'undefined' && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
export const dur = (s: number) => (prefersReducedMotion() ? 0 : s);
