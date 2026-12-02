import type { ModelEvent } from '../../types/monitoring';

const META: Record<ModelEvent['type'], { label: string; dot: string }> = {
  registered: { label: 'Registered', dot: '#6035ED' },
  promoted: { label: 'Promoted', dot: '#12B98A' },
  rolled_back: { label: 'Rolled back', dot: '#E65C75' },
};

export default function ModelHistory({ events }: { events: ModelEvent[] }) {
  const sorted = [...events].sort((a, b) => new Date(b.at).getTime() - new Date(a.at).getTime());
  return (
    <div className="card">
      <h2>Model history</h2>
      <ol className="timeline">
        {sorted.map((e, i) => {
          const m = META[e.type];
          const at = new Date(e.at);
          return (
            <li key={`${e.at}-${i}`} style={{ '--dot': m.dot } as React.CSSProperties}>
              <b>{m.label} · v{e.version}</b>
              <time dateTime={e.at}>{Number.isNaN(at.getTime()) ? e.at : at.toLocaleString()}</time>
              <p>{e.note}</p>
            </li>
          );
        })}
      </ol>
    </div>
  );
}
