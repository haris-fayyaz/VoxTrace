// Values that JS needs (charts, auto-loaded sample). Visual styles live in src/styles/voxtrace.css.
export const chartColors = {
  violet: '#6035ED',
  blue: '#3685FF',
  cyan: '#35C9F4',
  success: '#12B98A',
  danger: '#E65C75',
  grid: 'rgba(120,130,200,.25)',
};

// In mock mode, load a generated 12-second sample on first visit so the workspace looks populated.
export const AUTO_LOAD_SAMPLE = true;

export const MAX_FILE_MB = 25;
// Longest clip the backend analyses (it cuts anything longer).
export const MAX_ANALYSIS_SECONDS = 60;
export const MAX_FILE_BYTES = MAX_FILE_MB * 1024 * 1024;
export const ACCEPTED_AUDIO: Record<string, string[]> = {
  'audio/mpeg': ['.mp3'],
  'audio/wav': ['.wav'],
  'audio/x-wav': ['.wav'],
  'audio/mp4': ['.m4a'],
  'audio/x-m4a': ['.m4a'],
  'audio/flac': ['.flac'],
  'audio/x-flac': ['.flac'],
  'audio/ogg': ['.ogg', '.oga'],
  'application/ogg': ['.ogg'],
};
