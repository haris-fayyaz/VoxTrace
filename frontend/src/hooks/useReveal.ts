import { useEffect, useRef } from 'react';
import { gsap, prefersReducedMotion } from '../animations/animationConfig';
import { revealOnScroll } from '../animations/dashboardAnimations';

// Reveals children matching `selector` when the ref'd element scrolls into view.
export function useReveal<T extends HTMLElement>(selector = '.reveal', deps: unknown[] = []) {
  const ref = useRef<T>(null);
  useEffect(() => {
    const el = ref.current;
    if (!el || prefersReducedMotion()) return;
    const ctx = gsap.context(() => revealOnScroll(el, selector), el);
    return () => ctx.revert();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selector, ...deps]);
  return ref;
}
