import React, { useMemo, useState, useEffect } from 'react';
import { motion } from 'framer-motion';
import axios from 'axios';
import {
  Database, Activity, BarChart2, CheckCircle2,
  AlertTriangle, Clock, Cpu, Layers, ShieldCheck,
  GitBranch, FlaskConical, Server, TrendingUp, RefreshCw,
} from 'lucide-react';
import { useLanguage } from '../context/LanguageContext';

/* ── Helpers ────────────────────────────────────────────────────────────── */
const fmtDate = (iso) => {
  if (!iso) return '—';
  const d = new Date(iso);
  return (
    d.toLocaleDateString('en-GB', { day: '2-digit', month: 'short', year: 'numeric' }) +
    ' · ' +
    d.toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit' })
  );
};
const shortId = (id) => (id ? `${id.slice(0, 8)}…` : '—');

/* ── Shared card style ────────────────────────────────────────────────── */
const card = {
  background:     'rgba(255,255,255,0.03)',
  border:         '1px solid rgba(255,255,255,0.08)',
  borderRadius:   '12px',
  padding:        '14px',
  backdropFilter: 'blur(12px)',
};

const driftCol = (s) =>
  s === 'OK' ? '#00e676' : s === 'LOW' || s === 'HIGH' ? '#ff0055' : 'rgba(255,255,255,0.3)';

/* ── Section title ────────────────────────────────────────────────────── */
const SectionTitle = ({ icon: Icon, label, color = '#00e5ff' }) => (
  <div style={{ display: 'flex', alignItems: 'center', gap: '7px', marginBottom: '10px' }}>
    <Icon style={{ width: '13px', height: '13px', color }} />
    <span style={{
      fontSize: '10px', fontWeight: 700, color: 'rgba(255,255,255,0.45)',
      textTransform: 'uppercase', letterSpacing: '0.2em',
    }}>{label}</span>
  </div>
);

/* ── Metric chip ──────────────────────────────────────────────────────── */
const Chip = ({ label, value, color }) => (
  <div style={{ background: 'rgba(255,255,255,0.03)', borderRadius: '8px', padding: '6px 8px' }}>
    <div style={{ fontSize: '9px', color: 'rgba(255,255,255,0.35)', textTransform: 'uppercase', letterSpacing: '0.1em', marginBottom: '2px' }}>{label}</div>
    <div style={{ fontSize: '13px', fontWeight: 800, fontFamily: 'monospace', color, textShadow: `0 0 8px ${color}60` }}>{value ?? '—'}</div>
  </div>
);

/* ── Progress bar ─────────────────────────────────────────────────────── */
const Bar = ({ pct, color }) => (
  <div style={{ height: '4px', background: 'rgba(255,255,255,0.05)', borderRadius: '2px', overflow: 'hidden' }}>
    <motion.div
      initial={{ width: 0 }} animate={{ width: `${pct}%` }}
      transition={{ duration: 0.8, ease: 'easeOut' }}
      style={{ height: '100%', background: color, boxShadow: `0 0 8px ${color}`, borderRadius: '2px' }}
    />
  </div>
);

/* ══════════════════════════════════════════════════════════════════════ */
const MLOpsPanel = ({ mlflowInfo, monitorStats }) => {
  const { t } = useLanguage();
  const [healthInfo, setHealthInfo]   = useState(null);
  const [modelInfo,  setModelInfo]    = useState(null);
  const [history,    setHistory]      = useState([]);

  /* Fetch health + model-info + history on mount */
  useEffect(() => {
    const load = async () => {
      try {
        const [h, mi, hist] = await Promise.all([
          axios.get('http://localhost:5000/health'),
          axios.get('http://localhost:5000/model-info'),
          axios.get('http://localhost:5000/monitor/history?n=20'),
        ]);
        setHealthInfo(h.data);
        setModelInfo(mi.data);
        setHistory(hist.data || []);
      } catch (_) {}
    };
    load();
    const iv = setInterval(load, 30000);
    return () => clearInterval(iv);
  }, []);

  /* Pull data from props */
  const m6h  = mlflowInfo?.['6h']    ?? null;
  const mDly = mlflowInfo?.['daily'] ?? null;
  const total    = monitorStats?.total           ?? 0;
  const byModel  = monitorStats?.by_model        ?? {};
  const lastTs   = monitorStats?.last_timestamp  ?? null;
  const lastPred = monitorStats?.last_prediction ?? null;
  const lastSt   = monitorStats?.last_status     ?? null;
  const driftDet = monitorStats?.drift_detected  ?? false;
  const sensors  = monitorStats?.sensors         ?? {};

  const allSensors = useMemo(() => {
    const merged = {};
    const s6h  = sensors['6h']    ? Object.entries(sensors['6h'])    : [];
    const sDly = sensors['daily'] ? Object.entries(sensors['daily']) : [];
    [...sDly, ...s6h].forEach(([k, v]) => { merged[k] = v; });
    return Object.entries(merged);
  }, [sensors]);

  const shortLabel = (s) =>
    s.replace('Entrante de gaz catalyseur', 'In')
     .replace('Entrante gaz catalyseur', 'In')
     .replace('turbine', '')
     .trim();

  const lastCol =
    lastSt === 'Green'  ? '#00e676' :
    lastSt === 'Yellow' ? '#ffea00' : '#ff0055';

  const h6h    = healthInfo?.models?.['6h'];
  const hDaily = healthInfo?.models?.['daily'];

  /* Recent history mini sparkline values */
  const recentPreds = history.slice(-10).map(r => r.prediction ?? 0);
  const predMin = recentPreds.length ? Math.min(...recentPreds) : 99;
  const predMax = recentPreds.length ? Math.max(...recentPreds) : 100;
  const predRange = predMax - predMin || 0.1;

  return (
    <div style={{ ...card, padding: '24px 28px' }}>

      {/* ── Panel Header ──────────────────────────────────────────────── */}
      <div style={{ display: 'flex', alignItems: 'center', gap: '14px', marginBottom: '22px' }}>
        <div style={{
          width: '38px', height: '38px', borderRadius: '10px', flexShrink: 0,
          background: 'rgba(0,229,255,0.08)', border: '1px solid rgba(0,229,255,0.2)',
          display: 'flex', alignItems: 'center', justifyContent: 'center',
        }}>
          <Database style={{ width: '18px', height: '18px', color: '#00e5ff' }} />
        </div>
        <div>
          <h2 style={{
            margin: 0, fontSize: '13px', fontWeight: 800, color: '#00e5ff',
            textTransform: 'uppercase', letterSpacing: '0.2em',
            textShadow: '0 0 12px rgba(0,229,255,0.5)',
          }}>{t('mlopsTitle')}</h2>
          <p style={{
            margin: 0, fontSize: '10px', color: 'rgba(255,255,255,0.35)',
            textTransform: 'uppercase', letterSpacing: '0.15em', fontWeight: 600,
          }}>
            {t('mlopsSub')}
          </p>
        </div>

        {/* Global status badge */}
        <div style={{ marginLeft: 'auto', display: 'flex', gap: '8px', alignItems: 'center' }}>
          {/* Refresh indicator */}
          <div style={{
            display: 'flex', alignItems: 'center', gap: '5px',
            background: 'rgba(255,255,255,0.04)', border: '1px solid rgba(255,255,255,0.08)',
            borderRadius: '20px', padding: '4px 12px',
          }}>
            <RefreshCw style={{ width: '9px', height: '9px', color: 'rgba(255,255,255,0.3)' }} />
            <span style={{ fontSize: '9px', color: 'rgba(255,255,255,0.3)', fontWeight: 600, letterSpacing: '0.1em' }}>
              AUTO-REFRESH 30s
            </span>
          </div>

          {total === 0 ? (
            <div style={{
              display: 'flex', alignItems: 'center', gap: '6px',
              background: 'rgba(255,255,255,0.04)', border: '1px solid rgba(255,255,255,0.1)',
              borderRadius: '20px', padding: '5px 14px',
            }}>
              <Cpu style={{ width: '11px', height: '11px', color: 'rgba(255,255,255,0.4)' }} />
              <span style={{ fontSize: '10px', color: 'rgba(255,255,255,0.4)', fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.1em' }}>
                {t('awaitingPred')}
              </span>
            </div>
          ) : driftDet ? (
            <div style={{
              display: 'flex', alignItems: 'center', gap: '6px',
              background: 'rgba(255,0,85,0.08)', border: '1px solid rgba(255,0,85,0.3)',
              borderRadius: '20px', padding: '5px 14px',
            }}>
              <AlertTriangle style={{ width: '11px', height: '11px', color: '#ff0055' }} />
              <span style={{ fontSize: '10px', color: '#ff0055', fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.1em' }}>
                {t('driftDetected')}
              </span>
            </div>
          ) : (
            <div style={{
              display: 'flex', alignItems: 'center', gap: '6px',
              background: 'rgba(0,230,118,0.08)', border: '1px solid rgba(0,230,118,0.3)',
              borderRadius: '20px', padding: '5px 14px',
            }}>
              <CheckCircle2 style={{ width: '11px', height: '11px', color: '#00e676' }} />
              <span style={{ fontSize: '10px', color: '#00e676', fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.1em' }}>
                {t('sysNominal')}
              </span>
            </div>
          )}
        </div>
      </div>

      {/* ── 4-Column Grid ─────────────────────────────────────────────── */}
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr 1fr', gap: '16px' }}>

        {/* ════ Col 1: Model Registry ════ */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
          <SectionTitle icon={Layers} label={t('modelRegistry')} color="#00e5ff" />

          {[m6h, mDly].map((m, i) =>
            !m ? (
              <div key={i} style={{ ...card, opacity: 0.4 }}>
                <span style={{ fontSize: '11px', color: 'rgba(255,255,255,0.4)' }}>
                  {i === 0 ? '6h' : 'Daily'} — {t('runTraining')}
                </span>
              </div>
            ) : (
              <motion.div
                key={m.run_id || i}
                whileHover={{ scale: 1.01, borderColor: 'rgba(0,229,255,0.25)' }}
                style={{ ...card, position: 'relative', overflow: 'hidden' }}
              >
                {/* Shimmer bar */}
                <div style={{
                  position: 'absolute', top: 0, left: 0, right: 0, height: '2px',
                  background: `linear-gradient(90deg, transparent, ${i === 0 ? '#00e5ff' : '#b300ff'}80, transparent)`,
                }} />

                {/* Title + version tag */}
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '8px' }}>
                  <span style={{ fontSize: '11px', fontWeight: 800, color: i === 0 ? '#00e5ff' : '#b300ff', textTransform: 'uppercase', letterSpacing: '0.08em' }}>
                    {i === 0 ? '6h Ensemble' : 'Daily Ensemble'}
                  </span>
                  <div style={{ display: 'flex', gap: '4px' }}>
                    <span style={{
                      fontSize: '8px', fontFamily: 'monospace', fontWeight: 700,
                      background: 'rgba(0,230,118,0.12)', color: '#00e676',
                      border: '1px solid rgba(0,230,118,0.3)',
                      borderRadius: '4px', padding: '2px 6px', letterSpacing: '0.06em',
                    }}>
                      {m.version ?? 'v7'} · PROD
                    </span>
                  </div>
                </div>

                {/* Run ID */}
                <div style={{ display: 'flex', alignItems: 'center', gap: '5px', marginBottom: '8px' }}>
                  <GitBranch style={{ width: '9px', height: '9px', color: 'rgba(255,255,255,0.3)' }} />
                  <span style={{ fontSize: '9px', fontFamily: 'monospace', color: 'rgba(255,255,255,0.35)' }}>
                    {shortId(m.run_id)}
                  </span>
                  <span style={{ fontSize: '9px', color: 'rgba(255,255,255,0.2)', marginLeft: '4px' }}>
                    {m.experiment ?? 'SulfuricAcid_SoftSensor_v7'}
                  </span>
                </div>

                {/* Metrics grid */}
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '5px' }}>
                  <Chip label="MAE"     value={`${m.mae?.toFixed(4)}%`}  color="#00ffb3" />
                  <Chip label="RMSE"    value={`${m.rmse?.toFixed(4)}%`} color="#00e5ff" />
                  <Chip label="R²"      value={m.r2?.toFixed(4)}         color={i === 0 ? '#b300ff' : '#00e5ff'} />
                  <Chip label="P95 err" value={`${m.p95_error?.toFixed(4)}%`} color="#ffea00" />
                  <Chip label="<0.05%"  value={`${m.pct_005}%`}          color="#00ffb3" />
                  <Chip label="Features" value={m.n_features}            color="#ff7700" />
                </div>

                {/* Fallback status */}
                {healthInfo && (
                  <div style={{ display: 'flex', alignItems: 'center', gap: '5px', marginTop: '8px' }}>
                    <div style={{
                      width: '6px', height: '6px', borderRadius: '50%', flexShrink: 0,
                      background: (i === 0 ? h6h : hDaily)?.type === 'stacking_ensemble' ? '#00e676' : '#ffab00',
                      boxShadow: `0 0 6px ${(i === 0 ? h6h : hDaily)?.type === 'stacking_ensemble' ? '#00e676' : '#ffab00'}`,
                    }} />
                    <span style={{ fontSize: '9px', color: 'rgba(255,255,255,0.4)' }}>
                      {(i === 0 ? h6h : hDaily)?.type === 'stacking_ensemble'
                        ? t('stackActive')
                        : t('fallbackActive')}
                    </span>
                  </div>
                )}

                {/* Timestamp */}
                <div style={{ display: 'flex', alignItems: 'center', gap: '4px', marginTop: '6px' }}>
                  <Clock style={{ width: '10px', height: '10px', color: 'rgba(255,255,255,0.25)' }} />
                  <span style={{ fontSize: '9px', color: 'rgba(255,255,255,0.25)' }}>
                    {fmtDate(m.timestamp)}
                  </span>
                </div>
              </motion.div>
            )
          )}
        </div>

        {/* ════ Col 2: Prediction Audit ════ */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
          <SectionTitle icon={Activity} label={t('predictionAudit')} color="#b300ff" />

          {/* Counter */}
          <div style={{ ...card, textAlign: 'center', position: 'relative', overflow: 'hidden' }}>
            <div style={{
              position: 'absolute', inset: 0, pointerEvents: 'none',
              background: 'radial-gradient(ellipse at center, rgba(179,0,255,0.07), transparent 70%)',
            }} />
            <div style={{ fontSize: '10px', color: 'rgba(255,255,255,0.4)', textTransform: 'uppercase', letterSpacing: '0.2em', marginBottom: '6px' }}>
              {t('totalPreds')}
            </div>
            <motion.div
              key={total}
              initial={{ scale: 0.85, opacity: 0 }}
              animate={{ scale: 1, opacity: 1 }}
              transition={{ duration: 0.4 }}
              style={{ fontSize: '46px', fontWeight: 900, fontFamily: 'monospace', color: '#fff', lineHeight: 1, textShadow: '0 0 24px rgba(179,0,255,0.9)' }}
            >
              {total.toLocaleString()}
            </motion.div>
            <div style={{ marginTop: '6px', fontSize: '10px', color: 'rgba(255,255,255,0.2)' }}>
              {t('storedIn')}
            </div>
          </div>

          {/* By-model breakdown */}
          <div style={card}>
            <div style={{ fontSize: '10px', color: 'rgba(255,255,255,0.4)', textTransform: 'uppercase', letterSpacing: '0.15em', marginBottom: '10px' }}>
              By Model
            </div>
            {Object.keys(byModel).length === 0 ? (
              <div style={{ fontSize: '11px', color: 'rgba(255,255,255,0.25)', textAlign: 'center', padding: '8px 0' }}>
                No predictions yet
              </div>
            ) : (
              Object.entries(byModel).map(([model, count]) => {
                const pct = total > 0 ? (count / total) * 100 : 0;
                const col = model === '6h' ? '#00e5ff' : '#b300ff';
                return (
                  <div key={model} style={{ marginBottom: '10px' }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '4px' }}>
                      <span style={{ fontSize: '11px', fontWeight: 600, color: col }}>
                        {model === '6h' ? '6h Ensemble' : 'Daily Ensemble'}
                      </span>
                      <span style={{ fontSize: '11px', fontFamily: 'monospace', color: 'rgba(255,255,255,0.6)' }}>
                        {count} ({pct.toFixed(0)}%)
                      </span>
                    </div>
                    <Bar pct={pct} color={col} />
                  </div>
                );
              })
            )}
          </div>

          {/* Last prediction */}
          {lastTs && (
            <div style={card}>
              <div style={{ fontSize: '9px', color: 'rgba(255,255,255,0.35)', textTransform: 'uppercase', letterSpacing: '0.15em', marginBottom: '6px' }}>
                Last Prediction
              </div>
              <div style={{ fontSize: '24px', fontWeight: 800, fontFamily: 'monospace', color: '#fff', marginBottom: '6px' }}>
                {lastPred?.toFixed(4)}%
              </div>
              <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                <div style={{ width: '8px', height: '8px', borderRadius: '50%', background: lastCol, boxShadow: `0 0 8px ${lastCol}`, flexShrink: 0 }} />
                <span style={{ fontSize: '10px', color: 'rgba(255,255,255,0.4)' }}>
                  {lastSt} · {fmtDate(lastTs)}
                </span>
              </div>
            </div>
          )}

          {/* Mini sparkline of last 10 predictions */}
          {recentPreds.length > 1 && (
            <div style={card}>
              <div style={{ fontSize: '9px', color: 'rgba(255,255,255,0.35)', textTransform: 'uppercase', letterSpacing: '0.15em', marginBottom: '8px' }}>
                Last {recentPreds.length} Predictions
              </div>
              <svg width="100%" height="36" viewBox={`0 0 ${recentPreds.length * 20} 36`} preserveAspectRatio="none">
                <defs>
                  <linearGradient id="sparkGrad" x1="0" y1="0" x2="1" y2="0">
                    <stop offset="0%" stopColor="#00ffb3" />
                    <stop offset="100%" stopColor="#00e5ff" />
                  </linearGradient>
                </defs>
                <polyline
                  fill="none"
                  stroke="url(#sparkGrad)"
                  strokeWidth="2"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  points={recentPreds.map((v, i) => {
                    const x = i * 20 + 10;
                    const y = 32 - ((v - predMin) / predRange) * 28;
                    return `${x},${y}`;
                  }).join(' ')}
                />
                {recentPreds.map((v, i) => (
                  <circle key={i} cx={i * 20 + 10} cy={32 - ((v - predMin) / predRange) * 28}
                    r={i === recentPreds.length - 1 ? 3 : 1.5}
                    fill={i === recentPreds.length - 1 ? '#00e5ff' : 'rgba(0,229,255,0.4)'}
                  />
                ))}
              </svg>
              <div style={{ display: 'flex', justifyContent: 'space-between', marginTop: '2px' }}>
                <span style={{ fontSize: '9px', fontFamily: 'monospace', color: 'rgba(255,255,255,0.3)' }}>{predMin.toFixed(3)}%</span>
                <span style={{ fontSize: '9px', fontFamily: 'monospace', color: 'rgba(255,255,255,0.3)' }}>{predMax.toFixed(3)}%</span>
              </div>
            </div>
          )}
        </div>

        {/* ════ Col 3: Sensor Drift Monitor ════ */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
          <SectionTitle icon={BarChart2} label={t('driftMonitorTitle')} color={driftDet ? '#ff0055' : '#00e676'} />

          <div style={{ ...card, flex: 1, maxHeight: '460px', overflowY: 'auto' }}>
            {allSensors.length === 0 ? (
              <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', height: '120px', gap: '10px' }}>
                <TrendingUp style={{ width: '26px', height: '26px', color: 'rgba(255,255,255,0.15)' }} />
                <span style={{ fontSize: '11px', color: 'rgba(255,255,255,0.3)', textAlign: 'center', lineHeight: 1.6 }}>
                  Make a prediction to<br />start drift analysis
                </span>
              </div>
            ) : (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
                {/* Legend */}
                <div style={{ display: 'flex', gap: '10px', marginBottom: '4px' }}>
                  {[['OK', '#00e676'], ['LOW', '#ff0055'], ['HIGH', '#ff0055']].map(([s, c]) => (
                    <div key={s} style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
                      <div style={{ width: '6px', height: '6px', borderRadius: '50%', background: c }} />
                      <span style={{ fontSize: '9px', color: 'rgba(255,255,255,0.4)', textTransform: 'uppercase', letterSpacing: '0.08em' }}>{s}</span>
                    </div>
                  ))}
                </div>
                {allSensors.map(([sensor, info]) => {
                  const col   = driftCol(info.status);
                  const range = info.p90 - info.p10;
                  const pos   = range > 0 ? Math.min(Math.max((info.mean - info.p10) / range, 0), 1) : 0.5;
                  return (
                    <div key={sensor} style={{
                      padding: '8px 10px', borderRadius: '8px',
                      background: 'rgba(255,255,255,0.02)', border: `1px solid ${col}22`,
                    }}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '4px' }}>
                        <span title={sensor} style={{ fontSize: '10px', fontWeight: 600, color: 'rgba(255,255,255,0.7)', flex: 1, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                          {shortLabel(sensor)}
                        </span>
                        <span style={{ fontSize: '9px', fontWeight: 700, color: col, textTransform: 'uppercase', letterSpacing: '0.06em', marginLeft: '8px', flexShrink: 0 }}>
                          {info.status}
                        </span>
                      </div>
                      {/* Range bar with position marker */}
                      <div style={{ height: '4px', background: 'rgba(255,255,255,0.06)', borderRadius: '2px', position: 'relative' }}>
                        <div style={{ position: 'absolute', inset: 0, background: 'rgba(0,230,118,0.10)', borderRadius: '2px' }} />
                        <div style={{
                          position: 'absolute', top: '-1px', bottom: '-1px', width: '4px',
                          left: `${pos * 100}%`, transform: 'translateX(-50%)',
                          background: col, boxShadow: `0 0 6px ${col}`, borderRadius: '2px',
                        }} />
                      </div>
                      <div style={{ display: 'flex', justifyContent: 'space-between', marginTop: '3px' }}>
                        <span style={{ fontSize: '9px', color: 'rgba(255,255,255,0.25)', fontFamily: 'monospace' }}>p10: {info.p10}</span>
                        <span style={{ fontSize: '9px', color: col, fontFamily: 'monospace', fontWeight: 700 }}>{info.mean}</span>
                        <span style={{ fontSize: '9px', color: 'rgba(255,255,255,0.25)', fontFamily: 'monospace' }}>p90: {info.p90}</span>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        </div>

        {/* ════ Col 4: Model Health & Reproducibility ════ */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
          <SectionTitle icon={ShieldCheck} label={t('modelHealth')} color="#00ffb3" />

          {/* Server health */}
          <div style={card}>
            <div style={{ fontSize: '9px', color: 'rgba(255,255,255,0.35)', textTransform: 'uppercase', letterSpacing: '0.15em', marginBottom: '8px' }}>
              {t('inferServer')}
            </div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', marginBottom: '6px' }}>
              <Server style={{ width: '12px', height: '12px', color: healthInfo ? '#00e676' : '#ff0055' }} />
              <span style={{ fontSize: '11px', fontWeight: 700, color: healthInfo ? '#00e676' : '#ff0055' }}>
                {healthInfo ? 'Flask API · Online · Port 5000' : 'Connecting…'}
              </span>
            </div>
            {healthInfo && (
              <div style={{ display: 'flex', gap: '6px', flexWrap: 'wrap' }}>
                {[
                  ['6h Model',    h6h?.type    === 'stacking_ensemble' ? '#00e676' : '#ffab00', h6h?.type === 'stacking_ensemble' ? '4-model stack ✓' : 'XGB fallback'],
                  ['Daily Model', hDaily?.type === 'stacking_ensemble' ? '#00e676' : '#ffab00', hDaily?.type === 'stacking_ensemble' ? '4-model stack ✓' : 'XGB fallback'],
                ].map(([lbl, col, val]) => (
                  <div key={lbl} style={{ flex: 1, background: 'rgba(255,255,255,0.03)', borderRadius: '7px', padding: '5px 8px' }}>
                    <div style={{ fontSize: '9px', color: 'rgba(255,255,255,0.35)', marginBottom: '2px' }}>{lbl}</div>
                    <div style={{ fontSize: '10px', fontWeight: 700, color: col }}>{val}</div>
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* Reproducibility */}
          <div style={card}>
            <div style={{ fontSize: '9px', color: 'rgba(255,255,255,0.35)', textTransform: 'uppercase', letterSpacing: '0.15em', marginBottom: '8px' }}>
              {t('reproGuarantee')}
            </div>
            {[
              ['Random Seed',    '42 (all models)'],
              ['CV Strategy',    '5-fold KFold (6h) · 3-fold (Daily)'],
              ['Optuna Sampler', 'TPE · seed=42'],
              ['Train/Test',     '80% / 20% · stratified'],
              ['OOF Stacking',   'Zero data leakage'],
              ['Target Space',   'Logit (6h) · Raw % (Daily)'],
            ].map(([k, v]) => (
              <div key={k} style={{ display: 'flex', justifyContent: 'space-between', padding: '4px 0', borderBottom: '1px solid rgba(255,255,255,0.04)' }}>
                <span style={{ fontSize: '10px', color: 'rgba(255,255,255,0.4)' }}>{k}</span>
                <span style={{ fontSize: '10px', fontFamily: 'monospace', fontWeight: 600, color: 'rgba(255,255,255,0.75)' }}>{v}</span>
              </div>
            ))}
          </div>

          {/* Dataset provenance */}
          <div style={card}>
            <div style={{ fontSize: '9px', color: 'rgba(255,255,255,0.35)', textTransform: 'uppercase', letterSpacing: '0.15em', marginBottom: '8px' }}>
              {t('dataProvenance')}
            </div>
            {[
              { label: '6h Model', color: '#00e5ff', rows: `${modelInfo?.['6h']?.n_train ?? '—'} train / ${modelInfo?.['6h']?.n_test ?? '—'} test`, file: 'result_book2_clean.xlsx' },
              { label: 'Daily',    color: '#b300ff', rows: `${modelInfo?.['daily']?.n_train ?? '—'} train / ${modelInfo?.['daily']?.n_test ?? '—'} test`, file: 'training_data_enriched.xlsx' },
            ].map(({ label, color, rows, file }) => (
              <div key={label} style={{ marginBottom: '8px' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '2px' }}>
                  <span style={{ fontSize: '10px', fontWeight: 700, color }}>{label}</span>
                  <span style={{ fontSize: '10px', fontFamily: 'monospace', color: 'rgba(255,255,255,0.55)' }}>{rows}</span>
                </div>
                <div style={{ fontSize: '9px', color: 'rgba(255,255,255,0.3)', fontFamily: 'monospace' }}>{file}</div>
              </div>
            ))}
          </div>

          {/* Optuna trial summary */}
          <div style={card}>
            <div style={{ fontSize: '9px', color: 'rgba(255,255,255,0.35)', textTransform: 'uppercase', letterSpacing: '0.15em', marginBottom: '8px' }}>
              {t('hyperSearch')}
            </div>
            {[
              ['XGBoost',    '100 trials', '#00e5ff'],
              ['LightGBM',   '100 trials', '#00ffb3'],
              ['ExtraTrees',  '50 trials', '#ffab00'],
              ['MLP Neural',  '50 trials', '#b300ff'],
            ].map(([model, trials, color]) => (
              <div key={model} style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', padding: '3px 0' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                  <FlaskConical style={{ width: '9px', height: '9px', color }} />
                  <span style={{ fontSize: '10px', color: 'rgba(255,255,255,0.6)' }}>{model}</span>
                </div>
                <span style={{ fontSize: '10px', fontFamily: 'monospace', color, fontWeight: 700 }}>{trials}</span>
              </div>
            ))}
            <div style={{
              marginTop: '8px', padding: '6px 8px', borderRadius: '6px',
              background: 'rgba(0,230,118,0.06)', border: '1px solid rgba(0,230,118,0.15)',
              fontSize: '9px', color: '#00e676', textAlign: 'center', letterSpacing: '0.06em',
            }}>
              300 total Optuna trials per training run
            </div>
          </div>
        </div>

      </div>{/* end 4-col grid */}
    </div>
  );
};

export default MLOpsPanel;
