import { useEffect, useRef, useState } from 'react';

interface Props {
  label: string;
  prompt: string;
  confirmLabel: string;
  onConfirm: () => void;
  disabled?: boolean;
}

/** A button that asks "are you sure?" inline before running a destructive action. Escape cancels. */
export default function ConfirmAction({ label, prompt, confirmLabel, onConfirm, disabled }: Props) {
  const [asking, setAsking] = useState(false);
  const yes = useRef<HTMLButtonElement>(null);
  useEffect(() => { if (asking) yes.current?.focus(); }, [asking]);

  if (!asking) {
    return <button type="button" className="pill danger" onClick={() => setAsking(true)} disabled={disabled}>{label}</button>;
  }
  return (
    <span className="confirm" role="group" aria-label={prompt} onKeyDown={(e) => { if (e.key === 'Escape') setAsking(false); }}>
      <span aria-live="polite">{prompt}</span>
      <button ref={yes} type="button" className="pill danger" onClick={() => { setAsking(false); onConfirm(); }}>{confirmLabel}</button>
      <button type="button" className="pill" onClick={() => setAsking(false)}>Cancel</button>
    </span>
  );
}
