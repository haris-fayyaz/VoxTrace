import { useCallback, useRef, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { toast } from 'sonner';
import { analyzeAudio } from '../services/audioService';
import { errorMessage } from '../services/api';
import type { AnalysisStatus, SelectedAudio } from '../types/audio';
import type { AnalysisResult } from '../types/prediction';

// State machine: IDLE -> FILE_SELECTED -> READY -> ANALYZING -> COMPLETED (+ ERROR, CANCELLED)
export function useAudioAnalysis(saveHistory: boolean) {
  const navigate = useNavigate();
  const [status, setStatus] = useState<AnalysisStatus>('IDLE');
  const [audio, setAudio] = useState<SelectedAudio | null>(null);
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const selectAudio = useCallback((file: File, source: 'upload' | 'recording') => {
    abortRef.current?.abort();
    setAudio({ file, source });
    setResult(null);
    setError(null);
    setStatus('FILE_SELECTED');
  }, []);

  const markReady = useCallback((duration: number, peaks?: number[]) => {
    setAudio((a) => (a ? { ...a, duration, peaks } : a));
    setStatus((s) => (s === 'FILE_SELECTED' ? 'READY' : s));
  }, []);

  const fail = useCallback((message: string) => {
    setError(message);
    setStatus('ERROR');
    toast.error(message);
  }, []);

  const analyze = useCallback(async () => {
    if (!audio) return;
    const controller = new AbortController();
    abortRef.current = controller;
    setStatus('ANALYZING');
    setError(null);
    try {
      const r = await analyzeAudio(audio.file, saveHistory, controller.signal);
      if (controller.signal.aborted) return;
      setResult(r);
      setStatus('COMPLETED');
      if (r.history_id) toast.success('Saved to History', { action: { label: 'View History', onClick: () => navigate('/history') } });
      else toast.success('Analysis complete');
    } catch (e) {
      if (controller.signal.aborted) {
        setStatus('CANCELLED');
        toast.info('Analysis cancelled');
        return;
      }
      const m = errorMessage(e);
      setError(m);
      setStatus('ERROR');
      toast.error(m);
    }
  }, [audio, saveHistory, navigate]);

  const cancel = useCallback(() => abortRef.current?.abort(), []);

  const reset = useCallback(() => {
    abortRef.current?.abort();
    setAudio(null);
    setResult(null);
    setError(null);
    setStatus('IDLE');
  }, []);

  const canAnalyze = !!audio && audio.duration !== undefined && status !== 'ANALYZING' && status !== 'FILE_SELECTED';

  return { status, audio, result, error, canAnalyze, selectAudio, markReady, fail, analyze, cancel, reset };
}
