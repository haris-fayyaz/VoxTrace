import { useCallback, useEffect, useRef, useState } from 'react';
import { toast } from 'sonner';
import { MAX_ANALYSIS_SECONDS } from '../config/theme';
import { blobToWav } from '../utils/wav';

export function useAudioRecorder(onComplete: (file: File) => void) {
  const [isRecording, setIsRecording] = useState(false);
  const [seconds, setSeconds] = useState(0);
  const analyser = useRef<AnalyserNode | null>(null);
  const recorder = useRef<MediaRecorder | null>(null);
  const chunks = useRef<Blob[]>([]);
  const stream = useRef<MediaStream | null>(null);
  const ctx = useRef<AudioContext | null>(null);
  const timer = useRef<number | undefined>(undefined);
  const elapsed = useRef(0);
  const stopRef = useRef<() => void>(() => {});
  const onCompleteRef = useRef(onComplete);
  onCompleteRef.current = onComplete;

  const cleanup = useCallback(() => {
    window.clearInterval(timer.current);
    stream.current?.getTracks().forEach((t) => t.stop());
    stream.current = null;
    if (ctx.current && ctx.current.state !== 'closed') void ctx.current.close();
    ctx.current = null;
    analyser.current = null;
  }, []);

  const start = useCallback(async () => {
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined') {
      toast.error('Recording is not supported in this browser.');
      return;
    }
    try {
      const s = await navigator.mediaDevices.getUserMedia({
        // Browser voice processing can smooth away the artifacts a spoof detector relies on, so keep it off.
        audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
      });
      stream.current = s;
      const ac = new AudioContext();
      ctx.current = ac;
      const an = ac.createAnalyser();
      an.fftSize = 256;
      ac.createMediaStreamSource(s).connect(an);
      analyser.current = an;

      const mr = new MediaRecorder(s);
      chunks.current = [];
      mr.ondataavailable = (e) => { if (e.data.size) chunks.current.push(e.data); };
      mr.onstop = async () => {
        const blob = new Blob(chunks.current, { type: mr.mimeType });
        cleanup();
        try {
          const wav = await blobToWav(blob);
          const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
          onCompleteRef.current(new File([wav], `recording-${stamp}.wav`, { type: 'audio/wav' }));
        } catch {
          toast.error('Could not process the recording. Try again.');
        }
      };
      mr.start();
      recorder.current = mr;
      elapsed.current = 0;
      setSeconds(0);
      setIsRecording(true);
      timer.current = window.setInterval(() => {
        elapsed.current += 1;
        setSeconds(elapsed.current);
        if (elapsed.current >= MAX_ANALYSIS_SECONDS) {
          stopRef.current();
          toast.info(`Recording stopped at ${MAX_ANALYSIS_SECONDS} seconds, the longest clip VoxTrace analyses.`);
        }
      }, 1000);
    } catch (e) {
      cleanup();
      const denied = e instanceof DOMException && (e.name === 'NotAllowedError' || e.name === 'SecurityError');
      toast.error(denied ? 'Microphone permission was denied. Allow access in your browser settings and try again.' : 'Could not start recording. Is a microphone connected?');
    }
  }, [cleanup]);

  const stop = useCallback(() => {
    if (recorder.current && recorder.current.state !== 'inactive') recorder.current.stop();
    window.clearInterval(timer.current);
    setIsRecording(false);
  }, []);

  stopRef.current = stop;

  useEffect(() => () => {
    if (recorder.current && recorder.current.state === 'recording') {
      recorder.current.onstop = null;
      recorder.current.stop();
    }
    cleanup();
  }, [cleanup]);

  return { isRecording, seconds, analyser, start, stop };
}
