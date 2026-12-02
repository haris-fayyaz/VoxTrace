import type { ChampionChallenger, ModelSnapshot } from '../../types/monitoring';
import { pct } from '../../utils/format';
import Badge from '../ui/Badge';

const DECISION = { pending: ['info', 'Pending'], promoted: ['ok', 'Promoted'], rolled_back: ['bad', 'Rolled back'] } as const;

function Column({ label, m }: { label: string; m: ModelSnapshot }) {
  return (
    <div>
      <b>{label} · v{m.version}</b>
      <dl style={{ margin: 0 }}>
        <div className="kv"><dt>EER</dt><dd>{pct(m.eer)}</dd></div>
        <div className="kv"><dt>Spoof recall</dt><dd>{pct(m.recall)}</dd></div>
        <div className="kv"><dt>F1-score</dt><dd>{pct(m.f1)}</dd></div>
      </dl>
    </div>
  );
}

export default function ChampionChallengerCard({ c }: { c: ChampionChallenger }) {
  const [tone, text] = DECISION[c.decision];
  const at = new Date(c.evaluated_at);
  return (
    <div className="card">
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 12, flexWrap: 'wrap' }}>
        <h2 style={{ margin: 0 }}>Champion vs challenger</h2>
        <Badge t={tone}>{text}</Badge>
      </div>
      <div className="cc">
        <Column label="Champion" m={c.champion} />
        <Column label="Challenger" m={c.challenger} />
      </div>
      <p style={{ margin: 0, fontSize: 14, lineHeight: 1.55 }}>{c.reason}</p>
      <small style={{ display: 'block', marginTop: 6, color: 'var(--mute)' }}>Evaluated {Number.isNaN(at.getTime()) ? c.evaluated_at : at.toLocaleString()}</small>
    </div>
  );
}
