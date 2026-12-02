import { FlaskConical } from 'lucide-react';

export default function DemoBanner() {
  return (
    <div role="status" className="demo-banner">
      <FlaskConical className="i" style={{ color: '#D97706', fontSize: 18, marginTop: 2 }} />
      <p style={{ margin: 0 }}><strong>Demonstration data.</strong> These values come from the built-in mock service, not from a trained model. Set <code>VITE_USE_MOCK=false</code> in <code>.env</code> to load real results from the backend.</p>
    </div>
  );
}
