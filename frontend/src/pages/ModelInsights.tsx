import * as Tabs from '@radix-ui/react-tabs';
import AsyncState from '../components/ui/AsyncState';
import Badge from '../components/ui/Badge';
import DemoBanner from '../components/ui/DemoBanner';
import PageHeader from '../components/ui/PageHeader';
import { useLoad } from '../hooks/useLoad';
import { getModelInfo, getPerformance } from '../services/monitoringService';
import { pct } from '../utils/format';

export default function ModelInsights() {
  const model = useLoad(getModelInfo);
  const perf = useLoad(getPerformance);
  const info = model.data?.data;

  const rows: [string, string][] = info ? [
    ['Model', info.name], ['Version', info.version], ['Architecture', info.architecture],
    ['Feature representation', info.features], ['Registry status', info.registry_status],
    ...(info.decision_threshold !== undefined ? [['Decision threshold', info.decision_threshold.toFixed(3)] as [string, string]] : []),
    ...(info.trained_on ? [['Trained on', info.trained_on] as [string, string]] : []),
  ] : [];

  return (
    <div className="page">
      <PageHeader title="Model Insights" subtitle="The model behind each prediction and the experiments that led to it." />
      <Tabs.Root defaultValue="overview">
        <Tabs.List className="seg"><Tabs.Trigger value="overview">Selected model</Tabs.Trigger><Tabs.Trigger value="experiments">Experiments</Tabs.Trigger></Tabs.List>

        <Tabs.Content value="overview" style={{ animation: 'fadein .35s' }}>
          <AsyncState loading={model.loading} error={model.error} onRetry={model.reload}>
            {model.data && info && (
              <div className="stack">
                {model.data.isDemo && <DemoBanner />}
                <dl className="card" style={{ margin: 0 }}>
                  {rows.map(([k, v]) => <div className="kv" key={k}><dt>{k}</dt><dd>{v}</dd></div>)}
                  {(info.mlflow_run_url || info.run_id) && (
                    <div className="kv">
                      <dt>MLflow run</dt>
                      <dd>
                        {info.mlflow_run_url
                          ? <a className="link" href={info.mlflow_run_url} target="_blank" rel="noopener noreferrer">View in MLflow</a>
                          : info.run_id}
                      </dd>
                    </div>
                  )}
                </dl>
              </div>
            )}
          </AsyncState>
        </Tabs.Content>

        <Tabs.Content value="experiments" style={{ animation: 'fadein .35s' }}>
          <AsyncState loading={perf.loading} error={perf.error} onRetry={perf.reload}>
            {perf.data && (
              <div className="stack">
                {perf.data.isDemo && <DemoBanner />}
                <p style={{ margin: 0, color: 'var(--mute)', fontSize: 14 }}>Results on the {perf.data.data.comparison_split} split. Equal error rate: lower is better. Recall is for the spoof class.</p>
                {perf.data.data.comparison.length === 0 ? (
                  <div className="empty-state"><b>No experiment results yet</b><p>Results appear here once models have been trained and evaluated.</p></div>
                ) : (
                  <div className="grid3">
                    {perf.data.data.comparison.map((r) => (
                      <div key={r.model} className="card">
                        <div style={{ display: 'flex', justifyContent: 'space-between', gap: 8, alignItems: 'start' }}>
                          <h2 style={{ fontSize: 18 }}>{r.model}</h2>
                          {r.champion && <Badge t="ok">Champion</Badge>}
                        </div>
                        <dl style={{ margin: '10px 0 0' }}>
                          <div className="kv"><dt>EER ({perf.data!.data.comparison_split})</dt><dd>{pct(r.eer)}</dd></div>
                          <div className="kv"><dt>F1-score</dt><dd>{pct(r.f1)}</dd></div>
                          <div className="kv"><dt>Spoof recall</dt><dd>{pct(r.recall)}</dd></div>
                        </dl>
                        {r.run_url && <a className="link" style={{ display: 'inline-block', marginTop: 12, fontSize: 14 }} href={r.run_url} target="_blank" rel="noopener noreferrer">View in MLflow</a>}
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}
          </AsyncState>
        </Tabs.Content>
      </Tabs.Root>
    </div>
  );
}
