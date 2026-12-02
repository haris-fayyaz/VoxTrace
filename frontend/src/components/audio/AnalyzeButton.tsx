import { ArrowRight, Loader2, Zap } from 'lucide-react';
import type { AnalysisStatus } from '../../types/audio';

interface Props { status: AnalysisStatus; canAnalyze: boolean; hasAudio: boolean; onAnalyze: () => void; onCancel: () => void }

export default function AnalyzeButton({ status, canAnalyze, hasAudio, onAnalyze, onCancel }: Props) {
  const analyzing = status === 'ANALYZING';
  const hint = analyzing ? 'This usually takes a few seconds.'
    : !hasAudio ? 'Upload or record audio to begin.'
    : !canAnalyze ? 'Preparing your audio…'
    : status === 'COMPLETED' ? 'Analyze again, or add a different recording.'
    : 'Your recording is ready.';
  return (
    <div className="go-wrap">
      <button className="btn-go" data-magnetic onClick={onAnalyze} disabled={!canAnalyze} aria-busy={analyzing}>
        {analyzing ? <Loader2 className="i" style={{ animation: 'spin 1s linear infinite' }} /> : <Zap className="i" />}
        {analyzing ? 'Analyzing…' : 'Analyze Audio'}
        {!analyzing && <ArrowRight className="i" />}
      </button>
      <p className="go-hint" aria-live="polite">
        <span>{hint}</span>
        {analyzing && <button className="go-cancel" onClick={onCancel}>Cancel</button>}
      </p>
    </div>
  );
}
