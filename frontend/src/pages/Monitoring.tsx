import AsyncState from '../components/ui/AsyncState';
import DemoBanner from '../components/ui/DemoBanner';
import PageHeader from '../components/ui/PageHeader';
import ChampionChallengerCard from '../components/monitoring/ChampionChallengerCard';
import DriftChart from '../components/monitoring/DriftChart';
import DriftOverview from '../components/monitoring/DriftOverview';
import ModelHistory from '../components/monitoring/ModelHistory';
import MonitoringStatus from '../components/monitoring/MonitoringStatus';
import RequestStatsCard from '../components/monitoring/RequestStatsCard';
import { useLoad } from '../hooks/useLoad';
import { useReveal } from '../hooks/useReveal';
import { getDrift, getStats } from '../services/monitoringService';

export default function Monitoring() {
  const drift = useLoad(getDrift);
  const stats = useLoad(getStats);
  const ref = useReveal<HTMLDivElement>('.reveal', [drift.loading, stats.loading]);
  const d = drift.data?.data;
  const demo = !!(drift.data?.isDemo || stats.data?.isDemo);

  return (
    <div ref={ref} className="page">
      <PageHeader title="Drift Monitoring" subtitle="Compares newly received audio with the fixed reference sample the model was trained on." />
      <div className="stack">
        {demo && <DemoBanner />}

        <AsyncState loading={stats.loading} error={stats.error} onRetry={stats.reload}>
          {stats.data && <div className="reveal"><RequestStatsCard s={stats.data.data} /></div>}
        </AsyncState>

        <AsyncState loading={drift.loading} error={drift.error} onRetry={drift.reload}>
          {d && (
            <>
              {d.status === 'not_available' ? (
                <div className="empty-state reveal" role="status">
                  <b>Drift status</b>
                  <p>No monitoring data yet. Drift is calculated after enough requests have been received.</p>
                </div>
              ) : (
                <>
                  <div className="reveal"><MonitoringStatus d={d} /></div>
                  {d.history.length > 0 && (
                    <>
                      <div className="card reveal"><h2>Drift score over time</h2><DriftChart data={d.history} threshold={d.threshold} /></div>
                      <div className="reveal"><DriftOverview d={d} /></div>
                    </>
                  )}
                </>
              )}
              {d.champion_vs_challenger && <div className="reveal"><ChampionChallengerCard c={d.champion_vs_challenger} /></div>}
              {d.model_history && d.model_history.length > 0 && <div className="reveal"><ModelHistory events={d.model_history} /></div>}
              <div className="card reveal" style={{ color: 'var(--mute)', fontSize: 14, lineHeight: 1.65 }}>
                <h2 style={{ color: 'var(--ink)' }}>Reading this page</h2>
                <p style={{ margin: 0 }}>The reference data is a fixed sample of the original training distribution. Incoming data is newly received audio. A drift alert means the incoming distribution has changed. It does not by itself prove that predictions are wrong. A retrained model is only promoted to production after it passes evaluation checks.</p>
              </div>
            </>
          )}
        </AsyncState>
      </div>
    </div>
  );
}
