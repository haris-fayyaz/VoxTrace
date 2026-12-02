import * as Tabs from '@radix-ui/react-tabs';
import AsyncState from '../components/ui/AsyncState';
import Badge from '../components/ui/Badge';
import DemoBanner from '../components/ui/DemoBanner';
import PageHeader from '../components/ui/PageHeader';
import { useLoad } from '../hooks/useLoad';
import { getModelInfo } from '../services/monitoringService';

// Status stays "Planned" until real results exist. Update when an experiment is finished.
const EXPERIMENTS = [
  { name: 'MFCC + SVM', desc: 'Classical baseline using mel-frequency cepstral coefficients.' },
  { name: 'MFCC + Random Forest', desc: 'Tree-ensemble baseline on the same MFCC features.' },
  { name: 'Mel Spectrogram + CNN', desc: 'Convolutional network over mel spectrogram images.' },
];

export default function ModelInsights() {
  const { data, loading, error, reload } = useLoad(getModelInfo);
  return (
    <div className="page">
      <PageHeader title="Model Insights" subtitle="The model behind each prediction and the experiments that led to it." />
      <Tabs.Root defaultValue="overview">
        <Tabs.List className="seg"><Tabs.Trigger value="overview">Selected model</Tabs.Trigger><Tabs.Trigger value="experiments">Experiments</Tabs.Trigger></Tabs.List>
        <Tabs.Content value="overview" style={{ animation: 'fadein .35s' }}>
          <AsyncState loading={loading} error={error} onRetry={reload}>
            {data && (
              <div className="stack">
                {data.isDemo && <DemoBanner />}
                <dl className="card" style={{ margin: 0 }}>
                  {([['Model', data.data.name], ['Version', data.data.version], ['Architecture', data.data.architecture], ['Feature representation', data.data.features], ['Registry status', data.data.registry_status]] as [string, string][]).map(([k, v]) => (
                    <div className="kv" key={k}><dt>{k}</dt><dd>{v}</dd></div>
                  ))}
                </dl>
              </div>
            )}
          </AsyncState>
        </Tabs.Content>
        <Tabs.Content value="experiments" style={{ animation: 'fadein .35s' }}>
          <div className="grid3">
            {EXPERIMENTS.map((e) => (
              <div key={e.name} className="card">
                <div style={{ display: 'flex', justifyContent: 'space-between', gap: 8, alignItems: 'start' }}><h2 style={{ fontSize: 18 }}>{e.name}</h2><Badge>Planned</Badge></div>
                <p style={{ color: 'var(--mute)', fontSize: 14, margin: '8px 0 14px' }}>{e.desc}</p>
                <small style={{ color: 'var(--mute)' }}>Results will appear here once the experiment is complete.</small>
              </div>
            ))}
          </div>
        </Tabs.Content>
      </Tabs.Root>
    </div>
  );
}
