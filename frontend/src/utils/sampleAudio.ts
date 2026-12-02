import { encodeWav } from './wav';

// Generates a speech-like 12 s sample (voiced tone with syllable-style modulation) so the demo UI
// has real audio to show. It is synthetic. It is NOT a recording of a person.
export function makeSampleFile(seconds = 12, rate = 16000): File {
  const n = seconds * rate;
  const s = new Float32Array(n);
  let phase = 0;
  for (let i = 0; i < n; i++) {
    const t = i / rate;
    const syl = Math.pow(Math.max(0, Math.sin(2 * Math.PI * 3.1 * t + Math.sin(t * 1.7))), 1.4);
    const phrase = Math.sin(2 * Math.PI * 0.33 * t) > -0.55 ? 1 : 0.12;
    phase += (2 * Math.PI * (118 + 32 * Math.sin(2 * Math.PI * 0.7 * t))) / rate;
    let v = 0;
    for (let h = 1; h <= 9; h++) v += Math.sin(h * phase) / h;
    s[i] = (v + (Math.random() * 2 - 1) * 0.12) * syl * phrase * 0.32;
  }
  return new File([encodeWav(s, rate)], 'Voice Sample.wav', { type: 'audio/wav' });
}
