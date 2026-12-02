import { gsap, ease, MOTION } from './animationConfig';

export function revealOnScroll(root: Element, selector = '.reveal') {
  const targets = root.querySelectorAll(selector);
  if (!targets.length) return;
  gsap.from(targets, {
    y: 24,
    opacity: 0,
    duration: MOTION.slow,
    ease: ease.out,
    stagger: 0.07,
    clearProps: 'transform,opacity',
    scrollTrigger: { trigger: root, start: 'top 88%', once: true },
  });
}

export function pulseAlert(el: Element) {
  return gsap.fromTo(el, { scale: 1 }, { scale: 1.06, duration: 0.3, yoyo: true, repeat: 3, ease: 'sine.inOut' });
}
