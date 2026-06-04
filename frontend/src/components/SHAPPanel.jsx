import React, { useState, useEffect, useCallback } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import axios from 'axios';
import { Brain, Zap, Info, RefreshCw, TrendingUp, TrendingDown, Layers } from 'lucide-react';

/**
 * SHAPPanel — True Stacking-Ensemble SHAP Explainability
 *
 * Computes feature attributions correctly for a 4-model stacking ensemble
 * (XGBoost + LightGBM + ExtraTrees + MLP → Ridge meta-learner) by:
 *   1. Running TreeExplainer on each tree-based base model
 *   2. Weighting each model's SHAP values by its Ridge meta-learner coefficient
 *   3. Summing into a single ensemble-level attribution per feature
 *
 * Props:
 *   activeInputs   — current sensor readings from Dashboard
 *   selectedModel  — '6h' | 'daily'
 *   prediction     — current ensemble prediction (triggers refresh)
 */
const SHAPPanel = ({ activeInputs, selectedModel, prediction }) => {
  const [shapData,    setShapData]    = useState(null);
  const [loading,     setLoading]     = useState(false);
  const [error,       setError]       = useState(null);
  const [hoveredIdx,  setHoveredIdx]  = useState(null);
  const [showAll,     setShowAll]     = useState(false);

  // ── Fetch SHAP values whenever prediction changes ────────────────────────
  const fetchShap = useCallback(async () => {
    if (!activeInputs || Object.keys(activeInputs).length === 0) return;
    setLoading(true);
    setError(null);
    try {
      const res = await axios.post('http://localhost:5000/shap', {
        model:  selectedModel,
        inputs: activeInputs,
      });
      setShapData(res.data);
    } catch (e) {
      setError(
        e?.response?.data?.error ||
        'Backend unreachable — ensure Flask is running and `pip install shap` is done.'
      );
    } finally {
      setLoading(false);
    }
  }, [activeInputs, selectedModel]);

  useEffect(() => {
    fetchShap();
  }, [prediction]); // re-fetch every time the prediction changes

  // ── Derived display values ────────────────────────────────────────────────
  const items   = shapData?.shap_values ?? [];
  const maxAbs  = items.reduce((m, d) => Math.max(m, Math.abs(d.shap_value)), 0.001);
  const display = showAll ? items : items.slice(0, 10);

  const positiveCount = items.filter(d => d.shap_value >= 0).length;
  const negativeCount = items.filter(d => d.shap_value <  0).length;

  // ── Colour palette ────────────────────────────────────────────────────────
  const CYAN  = '#00e5ff';
  const ROSE  = '#ff4d6d';
  const GOLD  = '#ffcc00';

  return (
    <div style={{
      background:     'rgba(255,255,255,0.025)',
      border:         '1px solid rgba(255,255,255,0.07)',
      borderRadius:   '16px',
      padding:        '24px 26px',
      backdropFilter: 'blur(16px)',
      position:       'relative',
      overflow:       'hidden',
    }}>

      {/* Ambient glow */}
      <div style={{
        position: 'absolute', top: '-60px', right: '-40px',
        width: '220px', height: '220px',
        background: 'radial-gradient(circle, rgba(0,229,255,0.06), transparent 70%)',
        pointerEvents: 'none',
      }} />

      {/* ── Header ────────────────────────────────────────────────────────── */}
      <div style={{ display: 'flex', alignItems: 'center', gap: '12px', marginBottom: '20px' }}>
        <div style={{
          width: '36px', height: '36px', borderRadius: '10px', flexShrink: 0,
          background: 'rgba(0,229,255,0.08)', border: '1px solid rgba(0,229,255,0.18)',
          display: 'flex', alignItems: 'center', justifyContent: 'center',
        }}>
          <Brain style={{ width: '17px', height: '17px', color: CYAN }} />
        </div>

        <div style={{ flex: 1 }}>
          <h2 style={{
            margin: 0, fontSize: '12px', fontWeight: 800, color: CYAN,
            textTransform: 'uppercase', letterSpacing: '0.22em',
            textShadow: `0 0 12px ${CYAN}60`,
          }}>
            SHAP Feature Attribution
          </h2>
          <p style={{
            margin: 0, fontSize: '10px', color: 'rgba(255,255,255,0.35)',
            textTransform: 'uppercase', letterSpacing: '0.15em', fontWeight: 600,
          }}>
            XGBoost TreeExplainer · Exact Shapley Values · Real-Time
          </p>
        </div>

        {/* Summary badges */}
        <div style={{ display: 'flex', gap: '6px', alignItems: 'center' }}>
          {shapData && (
            <>
              <div style={{
                display: 'flex', alignItems: 'center', gap: '4px',
                background: 'rgba(0,229,255,0.08)', border: '1px solid rgba(0,229,255,0.2)',
                borderRadius: '20px', padding: '4px 10px',
              }}>
                <TrendingUp style={{ width: '9px', height: '9px', color: CYAN }} />
                <span style={{ fontSize: '9px', color: CYAN, fontWeight: 700 }}>+{positiveCount}</span>
              </div>
              <div style={{
                display: 'flex', alignItems: 'center', gap: '4px',
                background: 'rgba(255,77,109,0.08)', border: '1px solid rgba(255,77,109,0.2)',
                borderRadius: '20px', padding: '4px 10px',
              }}>
                <TrendingDown style={{ width: '9px', height: '9px', color: ROSE }} />
                <span style={{ fontSize: '9px', color: ROSE, fontWeight: 700 }}>{negativeCount}</span>
              </div>
            </>
          )}

          {/* Refresh button */}
          <button
            onClick={fetchShap}
            disabled={loading}
            style={{
              background: 'rgba(255,255,255,0.04)', border: '1px solid rgba(255,255,255,0.1)',
              borderRadius: '8px', padding: '6px 8px', cursor: loading ? 'wait' : 'pointer',
              display: 'flex', alignItems: 'center', gap: '4px',
              color: 'rgba(255,255,255,0.5)',
            }}
          >
            <RefreshCw
              style={{
                width: '11px', height: '11px',
                animation: loading ? 'spin 1s linear infinite' : 'none',
              }}
            />
          </button>
        </div>
      </div>

      {/* ── Baseline & Prediction summary strip ───────────────────────────── */}
      {shapData && (
        <div style={{
          display: 'grid', gridTemplateColumns: '1fr 1px 1fr 1px 1fr', gap: '0',
          background: 'rgba(255,255,255,0.03)', borderRadius: '10px',
          border: '1px solid rgba(255,255,255,0.07)', marginBottom: '12px', overflow: 'hidden',
        }}>
          {[
            { label: 'Baseline E[f(X)]', value: `${shapData.expected_value?.toFixed(3)}%`, color: 'rgba(255,255,255,0.6)' },
            { label: 'Ensemble Output',  value: `${shapData.prediction?.toFixed(4)}%`,     color: CYAN },
            { label: 'Features Used',   value: `${shapData.n_features} / 38`,             color: GOLD },
          ].map((item, i) => (
            <React.Fragment key={i}>
              {i > 0 && <div style={{ background: 'rgba(255,255,255,0.06)' }} />}
              <div style={{ padding: '10px 14px', textAlign: 'center' }}>
                <div style={{ fontSize: '9px', color: 'rgba(255,255,255,0.35)', textTransform: 'uppercase', letterSpacing: '0.12em', marginBottom: '4px' }}>
                  {item.label}
                </div>
                <div style={{ fontSize: '14px', fontWeight: 800, fontFamily: 'monospace', color: item.color, textShadow: `0 0 8px ${item.color}50` }}>
                  {item.value}
                </div>
              </div>
            </React.Fragment>
          ))}
        </div>
      )}

      {/* ── Meta-Learner Model Weights Strip ─────────────────────────────── */}
      {shapData?.model_weights && (
        <div style={{
          background: 'rgba(255,255,255,0.02)', borderRadius: '8px',
          border: '1px solid rgba(255,255,255,0.06)', padding: '10px 14px',
          marginBottom: '16px',
        }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '6px', marginBottom: '8px' }}>
            <Layers style={{ width: '10px', height: '10px', color: 'rgba(255,255,255,0.4)' }} />
            <span style={{ fontSize: '9px', color: 'rgba(255,255,255,0.35)', textTransform: 'uppercase', letterSpacing: '0.12em' }}>
              Ridge Meta-Learner Weights
            </span>
          </div>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr 1fr', gap: '6px' }}>
            {[
              { key: 'xgb',  label: 'XGBoost',    color: '#00e5ff' },
              { key: 'lgbm', label: 'LightGBM',   color: '#00ffb3' },
              { key: 'et',   label: 'ExtraTrees', color: '#ffab00' },
              { key: 'mlp',  label: 'MLP',        color: '#b300ff' },
            ].map(({ key, label, color }) => {
              const w = shapData.model_weights[key] ?? 0;
              return (
                <div key={key} style={{ textAlign: 'center' }}>
                  <div style={{ fontSize: '9px', color: 'rgba(255,255,255,0.35)', marginBottom: '4px' }}>{label}</div>
                  <div style={{ height: '3px', background: 'rgba(255,255,255,0.06)', borderRadius: '2px', marginBottom: '4px', overflow: 'hidden' }}>
                    <motion.div
                      initial={{ width: 0 }}
                      animate={{ width: `${w * 100}%` }}
                      transition={{ duration: 0.8, ease: 'easeOut' }}
                      style={{ height: '100%', background: color, boxShadow: `0 0 4px ${color}` }}
                    />
                  </div>
                  <div style={{ fontSize: '10px', fontWeight: 800, fontFamily: 'monospace', color: w > 0.05 ? color : 'rgba(255,255,255,0.2)' }}>
                    {(w * 100).toFixed(1)}%
                  </div>
                  {w < 0.05 && (
                    <div style={{ fontSize: '8px', color: 'rgba(255,0,85,0.6)', marginTop: '1px' }}>zeroed</div>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* ── Loading state ─────────────────────────────────────────────────── */}
      {loading && (
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '10px', padding: '32px 0', color: 'rgba(255,255,255,0.4)' }}>
          <div style={{
            width: '18px', height: '18px', borderRadius: '50%',
            border: '2px solid rgba(255,255,255,0.1)', borderTopColor: CYAN,
            animation: 'spin 0.8s linear infinite',
          }} />
          <span style={{ fontSize: '11px', letterSpacing: '0.15em', textTransform: 'uppercase' }}>
            Computing Shapley Values…
          </span>
        </div>
      )}

      {/* ── Error state ───────────────────────────────────────────────────── */}
      {error && !loading && (
        <div style={{
          background: 'rgba(255,77,109,0.06)', border: '1px solid rgba(255,77,109,0.2)',
          borderRadius: '10px', padding: '14px 16px',
          display: 'flex', alignItems: 'flex-start', gap: '10px',
        }}>
          <Info style={{ width: '13px', height: '13px', color: ROSE, flexShrink: 0, marginTop: '1px' }} />
          <span style={{ fontSize: '11px', color: ROSE, lineHeight: 1.5 }}>{error}</span>
        </div>
      )}

      {/* ── Waterfall bars ────────────────────────────────────────────────── */}
      {!loading && !error && shapData && (
        <>
          {/* Legend */}
          <div style={{ display: 'flex', gap: '16px', marginBottom: '12px', alignItems: 'center' }}>
            <span style={{ fontSize: '9px', color: 'rgba(255,255,255,0.35)', textTransform: 'uppercase', letterSpacing: '0.12em' }}>
              Feature Impact on Prediction
            </span>
            <div style={{ display: 'flex', gap: '12px', marginLeft: 'auto' }}>
              {[
                { color: CYAN, label: '↑ Pushes Higher' },
                { color: ROSE, label: '↓ Pushes Lower' },
              ].map(({ color, label }) => (
                <div key={label} style={{ display: 'flex', alignItems: 'center', gap: '5px' }}>
                  <div style={{ width: '10px', height: '3px', borderRadius: '2px', background: color, boxShadow: `0 0 4px ${color}` }} />
                  <span style={{ fontSize: '9px', color: 'rgba(255,255,255,0.4)' }}>{label}</span>
                </div>
              ))}
            </div>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '5px' }}>
            <AnimatePresence>
              {display.map((item, idx) => {
                const isPos    = item.shap_value >= 0;
                const barColor = isPos ? CYAN : ROSE;
                const barPct   = (Math.abs(item.shap_value) / maxAbs) * 100;
                const isHov    = hoveredIdx === idx;

                return (
                  <motion.div
                    key={item.feature}
                    initial={{ opacity: 0, x: -10 }}
                    animate={{ opacity: 1, x: 0 }}
                    transition={{ delay: idx * 0.035, duration: 0.3 }}
                    onMouseEnter={() => setHoveredIdx(idx)}
                    onMouseLeave={() => setHoveredIdx(null)}
                    style={{
                      display: 'grid',
                      gridTemplateColumns: '140px 1fr 80px',
                      alignItems: 'center',
                      gap: '10px',
                      padding: '7px 10px',
                      borderRadius: '8px',
                      background: isHov ? 'rgba(255,255,255,0.04)' : 'transparent',
                      border: `1px solid ${isHov ? `${barColor}30` : 'transparent'}`,
                      cursor: 'default',
                      transition: 'all 0.18s ease',
                    }}
                  >
                    {/* Feature label */}
                    <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                      <div style={{
                        width: '5px', height: '5px', borderRadius: '50%', flexShrink: 0,
                        background: barColor, boxShadow: `0 0 5px ${barColor}`,
                      }} />
                      <span
                        title={item.feature}
                        style={{
                          fontSize: '10px', fontWeight: 600,
                          color: isHov ? 'rgba(255,255,255,0.9)' : 'rgba(255,255,255,0.65)',
                          whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis',
                        }}
                      >
                        {item.label}
                      </span>
                    </div>

                    {/* Bar track */}
                    <div style={{ position: 'relative', height: '8px', background: 'rgba(255,255,255,0.04)', borderRadius: '4px', overflow: 'hidden' }}>
                      <motion.div
                        initial={{ width: 0 }}
                        animate={{ width: `${barPct}%` }}
                        transition={{ duration: 0.6, ease: 'easeOut', delay: idx * 0.03 }}
                        style={{
                          position: 'absolute',
                          top: 0, bottom: 0,
                          left: isPos ? 0 : 'auto',
                          right: isPos ? 'auto' : 0,
                          background: `linear-gradient(90deg, ${barColor}aa, ${barColor})`,
                          boxShadow: isHov ? `0 0 8px ${barColor}80` : `0 0 4px ${barColor}40`,
                          borderRadius: '4px',
                        }}
                      />
                      {/* Zero line */}
                      <div style={{
                        position: 'absolute', top: 0, bottom: 0,
                        left: isPos ? '0%' : `${100 - barPct}%`,
                        width: '1px', background: `${barColor}60`,
                      }} />
                    </div>

                    {/* SHAP value + sensor value + per-model breakdown on hover */}
                    <div style={{ textAlign: 'right' }}>
                      <div style={{
                        fontSize: '11px', fontWeight: 800, fontFamily: 'monospace',
                        color: barColor, textShadow: isHov ? `0 0 8px ${barColor}` : 'none',
                      }}>
                        {item.shap_value >= 0 ? '+' : ''}{item.shap_value.toFixed(4)}
                      </div>
                      {isHov && (
                        <div style={{ marginTop: '4px' }}>
                          <div style={{ fontSize: '9px', color: 'rgba(255,255,255,0.3)', fontFamily: 'monospace', marginBottom: '3px' }}>
                            val: {item.display_value}
                          </div>
                          {item.contributions && (
                            <div style={{ display: 'flex', flexDirection: 'column', gap: '1px', alignItems: 'flex-end' }}>
                              {[
                                { key: 'xgb',  color: '#00e5ff', label: 'XGB' },
                                { key: 'lgbm', color: '#00ffb3', label: 'LGB' },
                                { key: 'et',   color: '#ffab00', label: 'ET ' },
                              ].map(({ key, color, label }) => (
                                <div key={key} style={{ fontSize: '8px', fontFamily: 'monospace', color }}>
                                  {label}: {item.contributions[key] >= 0 ? '+' : ''}{item.contributions[key].toFixed(4)}
                                </div>
                              ))}
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  </motion.div>
                );
              })}
            </AnimatePresence>
          </div>

          {/* Show more / less toggle */}
          {items.length > 10 && (
            <button
              onClick={() => setShowAll(v => !v)}
              style={{
                marginTop: '12px', width: '100%', padding: '8px',
                background: 'rgba(255,255,255,0.03)', border: '1px solid rgba(255,255,255,0.08)',
                borderRadius: '8px', color: 'rgba(255,255,255,0.45)', fontSize: '10px',
                cursor: 'pointer', fontWeight: 700, letterSpacing: '0.1em',
                textTransform: 'uppercase', transition: 'all 0.2s ease',
              }}
              onMouseEnter={e => e.currentTarget.style.background = 'rgba(0,229,255,0.06)'}
              onMouseLeave={e => e.currentTarget.style.background = 'rgba(255,255,255,0.03)'}
            >
              {showAll ? `▲  Show Top 10` : `▼  Show All ${items.length} Features`}
            </button>
          )}

          {/* Interpretation note */}
          <div style={{
            marginTop: '14px', padding: '10px 14px',
            background: 'rgba(255,204,0,0.04)', border: '1px solid rgba(255,204,0,0.12)',
            borderRadius: '8px', display: 'flex', gap: '8px', alignItems: 'flex-start',
          }}>
            <Zap style={{ width: '11px', height: '11px', color: GOLD, flexShrink: 0, marginTop: '1px' }} />
            <p style={{ margin: 0, fontSize: '10px', color: 'rgba(255,255,255,0.4)', lineHeight: 1.6 }}>
              <span style={{ color: GOLD, fontWeight: 700 }}>How to read: </span>
              Each bar shows how much a feature pushes the prediction
              above <span style={{ color: CYAN }}>↑</span> or below <span style={{ color: ROSE }}>↓</span> the
              model baseline of <span style={{ fontFamily: 'monospace', color: 'rgba(255,255,255,0.65)' }}>
                {shapData.expected_value?.toFixed(3)}%
              </span>. Longer bar = larger impact. SHAP values sum to the prediction gap from baseline.
            </p>
          </div>
        </>
      )}

      {/* No data yet */}
      {!loading && !error && !shapData && (
        <div style={{ textAlign: 'center', padding: '40px 0', color: 'rgba(255,255,255,0.25)' }}>
          <Brain style={{ width: '30px', height: '30px', margin: '0 auto 12px', opacity: 0.4 }} />
          <p style={{ fontSize: '11px', margin: 0 }}>Run a prediction to compute SHAP values</p>
        </div>
      )}

      {/* CSS spin animation */}
      <style>{`@keyframes spin { from { transform: rotate(0deg); } to { transform: rotate(360deg); } }`}</style>
    </div>
  );
};

export default SHAPPanel;
