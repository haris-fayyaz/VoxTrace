import { useEffect, useRef } from 'react';
import { X } from 'lucide-react';
import { gsap, prefersReducedMotion } from '../../animations/animationConfig';
import { scrollToWorkspace } from '../../utils/scroll';

const STEPS = [
  ['Add audio', 'Upload an MP3, WAV, M4A, FLAC or OGG file, or record your voice with the microphone.'],
  ['Analyze', 'VoxTrace sends the recording to the detection model and shows progress.'],
  ['Read the result', 'You get a Bona Fide or Spoof classification with a confidence score and details.'],
];

export default function DemoDialog({ open, onClose }: { open: boolean; onClose: () => void }) {
  const box = useRef<HTMLDivElement>(null);
  const close = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (!open) return;
    close.current?.focus();
    if (!prefersReducedMotion() && box.current) gsap.fromTo(box.current, { y: 30, scale: 0.96, opacity: 0 }, { y: 0, scale: 1, opacity: 1, duration: 0.32, ease: 'back.out(1.6)' });
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') onClose(); };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  if (!open) return null;
  return (
    <div className="dlg-bg" onClick={onClose}>
      <div ref={box} className="dlg" role="dialog" aria-modal="true" aria-labelledby="demo-title" onClick={(e) => e.stopPropagation()}>
        <button ref={close} className="x" onClick={onClose} aria-label="Close"><X className="i" /></button>
        <h2 id="demo-title">How VoxTrace works</h2>
        <ol>
          {STEPS.map(([t, d], i) => (
            <li key={t}><span className="n">{i + 1}</span><div><b>{t}</b><p>{d}</p></div></li>
          ))}
        </ol>
        <button className="btn-go" data-magnetic onClick={() => { onClose(); setTimeout(scrollToWorkspace, 60); }}>Try it now</button>
      </div>
    </div>
  );
}
