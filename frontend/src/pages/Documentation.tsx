import PageHeader from '../components/ui/PageHeader';
import { useReveal } from '../hooks/useReveal';

const SECTIONS = [
  ['What VoxTrace does', 'VoxTrace analyzes an audio recording and estimates whether the speech is genuine human speech or AI-generated or manipulated. It adds one more layer of audio authenticity assessment.'],
  ['How analysis works', 'You upload a file or record from your microphone. The recording is sent to the detection model, which returns a classification and a confidence score. Recordings made in the browser are converted to WAV before they are sent.'],
  ['Bona Fide and Spoof', 'Bona Fide means the model judges the speech to be genuine. Spoof means the model judges it to be synthetic or manipulated. The confidence score shows how strongly the model supports its own decision.'],
  ['Model information', 'The Model Insights page shows which model produced a prediction, its version and its features. The Analytics page shows evaluation metrics. The Monitoring page tracks whether new audio differs from the training data.'],
  ['Limitations', 'VoxTrace gives an estimate, not proof. It does not identify speakers, establish who created or cloned a voice, or determine intent. Poor audio quality, heavy compression and new voice-generation methods can reduce accuracy.'],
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
