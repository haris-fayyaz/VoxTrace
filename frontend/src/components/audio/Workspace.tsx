import { useEffect, useRef } from 'react';
import { Link } from 'react-router-dom';
import { AudioLines, Cpu, FileText, TrendingUp } from 'lucide-react';
import { AUTO_LOAD_SAMPLE } from '../../config/theme';
import { useAudioAnalysis } from '../../hooks/useAudioAnalysis';
import { useAudioRecorder } from '../../hooks/useAudioRecorder';
import { useReveal } from '../../hooks/useReveal';
import { USE_MOCK } from '../../services/api';
import { makeSampleFile } from '../../utils/sampleAudio';
import AnalysisResult from './AnalysisResult';
import AnalyzeButton from './AnalyzeButton';
import AudioPlayer from './AudioPlayer';
import AudioRecorder from './AudioRecorder';
import AudioUploader from './AudioUploader';

export default function Workspace() {
  const a = useAudioAnalysis();
  const rec = useAudioRecorder((file) => a.selectAudio(file, 'recording'));
  const ref = useReveal<HTMLElement>('.tabs, .drop, .mid, .res');
  const sampled = useRef(false);
  const { selectAudio } = a;

  // Demo mode only: load a generated sample so the workspace is populated on first visit.
  useEffect(() => {
    if (AUTO_LOAD_SAMPLE && USE_MOCK && !sampled.current) {
      sampled.current = true;
      selectAudio(makeSampleFile(), 'upload');
    }
  }, [selectAudio]);

  return (
    <section ref={ref} id="workspace" className="panel" data-spot aria-label="Audio analysis workspace">
      <div className="tabs">
        <span className="tab on" aria-current="page"><AudioLines className="i" /> Audio Analysis</span>
        <Link to="/model-insights" className="tab"><Cpu className="i" /> Model Insights</Link>
        <Link to="/monitoring" className="tab"><TrendingUp className="i" /> Drift Monitor</Link>
        <Link to="/analytics" className="tab"><FileText className="i" /> Reports</Link>
      </div>

      {rec.isRecording
        ? <AudioRecorder analyser={rec.analyser} seconds={rec.seconds} onStop={rec.stop} />
        : <AudioUploader onFile={(f) => selectAudio(f, 'upload')} onRecord={rec.start} />}

      <div className="mid">
        <AudioPlayer audio={a.audio} scanning={a.status === 'ANALYZING'} onReady={a.markReady} onError={a.fail} onClear={a.reset} />
        <AnalyzeButton status={a.status} canAnalyze={a.canAnalyze} hasAudio={!!a.audio} onAnalyze={a.analyze} onCancel={a.cancel} />
      </div>

      <AnalysisResult status={a.status} result={a.result} error={a.error} audio={a.audio} onRetry={a.analyze} />
    </section>
  );
}
