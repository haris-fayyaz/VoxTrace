import PageHeader from '../components/ui/PageHeader';
import { useReveal } from '../hooks/useReveal';

const SECTIONS = [
  ['What VoxTrace does', 'VoxTrace analyzes an audio recording and estimates whether the speech is genuine human speech or AI-generated or manipulated. It adds one more layer of audio authenticity assessment.'],
  ['How a recording is analysed', 'The audio is split into 4-second windows that start every 2 seconds, so neighbouring windows overlap. A clip of 4 seconds or less is analysed as a single window. Each window gets a spoof score. The verdict for the file comes from the mean of all window scores, compared with the model’s decision threshold. The Segment Timeline in the result shows every window, and the share of windows flagged on their own is reported as well.'],
  ['The 60-second limit', 'Only the first 60 seconds of a recording are analysed. If a file is longer, the result says so. Files can be up to 25 MB, in MP3, WAV, M4A, FLAC or OGG format. Recordings made in the browser are converted to WAV before they are sent, with the browser’s noise suppression and echo cancellation turned off.'],
  ['Bona fide and spoof', 'Bona fide means the model judges the speech to be genuine. Spoof means the model judges it to be synthetic or manipulated.'],
  ['What the confidence score means', 'Confidence shows how far the mean score is from the decision threshold. It is 50% right at the threshold and approaches 100% at the extremes. It is score-based and is not a calibrated probability, so 90% does not mean there is a 90% chance the verdict is right.'],
  ['Model information', 'The Model Insights page shows which model produced a prediction, its version, how it was trained and how it compares with the other models. The Analytics page shows evaluation metrics on the test and dev splits. The Monitoring page shows request statistics and, once enough requests have been received, whether new audio differs from the training data.'],
  ['History and privacy', 'When “Save this recording to my history” is on, VoxTrace keeps the audio and its result for 7 days. Saved recordings are visible only from this browser, and you can delete them any time from History. Your browser holds an anonymous ID that links it to its saved recordings, so using another browser or device, or clearing this site’s data, means those recordings won’t appear in History. Anonymous scores and timing are recorded for monitoring even when you don’t save. No audio and no browser ID go into those records.'],
  ['Limitations', 'VoxTrace gives an estimate, not proof. It does not identify speakers, establish who created or cloned a voice, or determine intent. Test results include attack types the model never saw in training, and they are lower than the dev results. Poor audio quality, heavy compression and new voice-generation methods can reduce accuracy.'],
];

export default function Documentation() {
  const ref = useReveal<HTMLDivElement>('.reveal');
  return (
    <div ref={ref} className="page">
      <PageHeader title="Documentation" subtitle="A short guide to what VoxTrace does and where its limits are." />
      <div className="stack" style={{ maxWidth: 760 }}>
        {SECTIONS.map(([t, d]) => (
          <section key={t} className="card reveal"><h2>{t}</h2><p style={{ margin: '6px 0 0', color: 'var(--mute)', lineHeight: 1.65 }}>{d}</p></section>
        ))}
      </div>
    </div>
  );
}
