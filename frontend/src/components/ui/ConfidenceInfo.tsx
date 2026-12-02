import { Info } from 'lucide-react';

export const CONFIDENCE_TIP = 'Score-based: it shows how far the model’s mean score is from its decision threshold. It is not a calibrated probability.';

/** Small info button with a tooltip that opens on hover and keyboard focus. `id` must be unique on the page. */
export default function ConfidenceInfo({ id }: { id: string }) {
  return (
    <button type="button" className="info" aria-label="What does confidence mean?" aria-describedby={id}>
      <Info className="i" />
      <small id={id} role="tooltip" className="tip">{CONFIDENCE_TIP}</small>
    </button>
  );
}
