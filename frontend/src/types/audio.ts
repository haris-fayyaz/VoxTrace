export type AnalysisStatus = 'IDLE' | 'FILE_SELECTED' | 'READY' | 'ANALYZING' | 'COMPLETED' | 'ERROR' | 'CANCELLED';

export interface SelectedAudio {
  file: File;
  source: 'upload' | 'recording';
  duration?: number; // set once the waveform has decoded the file (FILE_SELECTED -> READY)
  peaks?: number[]; // 0-1 loudness per time slice, computed from the decoded audio
}
