import React, { useState, useEffect, useCallback, useRef } from 'react';
import axios from 'axios';
import { motion, AnimatePresence } from 'framer-motion';
import { Download, ChevronDown, Database, Brain, Cpu, Zap } from 'lucide-react';
import { AreaChart, Area, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid } from 'recharts';
import PredictionGauge from './PredictionGauge';
import SensorGrid from './SensorGrid';
import DiagnosticPanel from './DiagnosticPanel';
import MLOpsPanel from './MLOpsPanel';
import SHAPPanel from './SHAPPanel';
import { useLanguage } from '../context/LanguageContext';

// Initial sensor values are loaded dynamically from /optimal-bounds at startup.

/* High-Tech Recharts Tooltip */
const CustomTooltip = ({ active, payload, label }) => {
  if (!active || !payload?.length) return null;
  return (
    <div className="glass-panel !rounded-xl !p-0 overflow-hidden shadow-glow-teal border border-neonCyan/30">
      <div className="bg-white/5 border-b border-white/10 px-4 py-2">
        <p className="text-[10px] uppercase tracking-[0.2em] text-white/50 font-bold flex items-center gap-2">
          <span className="w-1.5 h-1.5 rounded-full bg-neonCyan block mt-[-1px]"></span>
          Test #: {label}
        </p>
      </div>
      <div className="px-5 py-4 bg-darkBg/60">
        <p className="text-2xl font-extrabold text-white font-mono tracking-tight drop-shadow-[0_0_10px_rgba(0,229,255,0.8)]">
          {payload[0].value.toFixed(2)}
          <span className="text-sm text-white/40 ml-1.5">%</span>
        </p>
      </div>
    </div>
  );
};

/* Glowing pulse dot for chart */
const CustomDot = (props) => {
  const { cx, cy, index, payload } = props;
  if (!cx || !cy) return null;
  if (index !== props.dataLength - 1) return null;
  return (
    <g>
      <circle cx={cx} cy={cy} r={8} fill="rgba(0, 229, 255, 0.25)" className="animate-ping origin-center" />
      <circle cx={cx} cy={cy} r={4} fill="#00e5ff" stroke="#fff" strokeWidth={1} filter="drop-shadow(0 0 5px #00e5ff)" />
    </g>
  );
};

const Dashboard = () => {
  const { t } = useLanguage();
  const [activeInputs, setActiveInputs] = useState({});
  const [boundsReady, setBoundsReady] = useState(false);
  const [prediction, setPrediction] = useState(0);
  const [insights, setInsights] = useState(null);
  const [historyData, setHistoryData] = useState([]);
  const [testCount, setTestCount] = useState(0);
  const [selectedModel, setSelectedModel] = useState('6h');
  const [mlflowInfo,   setMlflowInfo]   = useState(null);
  const [monitorStats, setMonitorStats] = useState(null);

  // Explicit prediction function — accepts optional inputOverride to avoid stale closure
  const executePrediction = async (inputOverride = null) => {
    // If inputOverride is a React Event (e.g., from onClick), ignore it and use activeInputs.
    const inputs = (inputOverride && typeof inputOverride === 'object' && !inputOverride.nativeEvent) 
                   ? inputOverride 
                   : activeInputs;
    if (!inputs || Object.keys(inputs).length === 0) return;
    try {
      const response = await axios.post('http://localhost:5000/predict', {
        model: selectedModel,
        inputs: inputs
      });

      const predVal = response.data.prediction;
      setPrediction(predVal);
      setInsights(response.data.insights);

      setHistoryData(prev => {
        const newData = [...prev, { time: testCount + 1, efficiency: predVal }];
        if (newData.length > 25) return newData.slice(newData.length - 25);
        return newData;
      });
      setTestCount(c => c + 1);
    } catch (err) {
      console.error("Backend unreachable. Start the flask api on port 5000.");
    }
  };

  // On mount (or model switch): fetch /optimal-bounds, compute midpoints,
  // set activeInputs, then fire the first prediction with those values.
  useEffect(() => {
    const initFromBounds = async () => {
      try {
        const res = await axios.get(`http://localhost:5000/optimal-bounds?model=${selectedModel}`);
        const bounds = res.data; // { featureName: { p10, p90, advice }, ... }
        const midpoints = {};
        Object.entries(bounds).forEach(([feat, bdata]) => {
          midpoints[feat] = parseFloat(((bdata.p10 + bdata.p90) / 2).toFixed(3));
        });
        setActiveInputs(midpoints);
        setBoundsReady(true);
        // Pass midpoints directly to avoid stale closure on first render
        await executePrediction(midpoints);
      } catch (err) {
        console.warn('Could not fetch optimal bounds — using empty inputs.', err);
        setBoundsReady(true);
      }
    };
    setBoundsReady(false);
    initFromBounds();
  }, [selectedModel]);

  // Fetch MLOps telemetry on mount + every 30 s
  useEffect(() => {
    const fetchMLOps = async () => {
      try {
        const [infoRes, statsRes] = await Promise.all([
          axios.get('http://localhost:5000/mlflow/info'),
          axios.get('http://localhost:5000/monitor/stats'),
        ]);
        setMlflowInfo(infoRes.data);
        setMonitorStats(statsRes.data);
      } catch (_) { /* backend not ready yet */ }
    };
    fetchMLOps();
    const iv = setInterval(fetchMLOps, 30000);
    return () => clearInterval(iv);
  }, []);

  const handleInputChange = useCallback((key, value) => {
    setActiveInputs(prev => ({
      ...prev,
      [key]: value === '' ? '' : Number(value)
    }));
  }, []);

  const stagger = {
    hidden: { opacity: 0 },
    show: {
      opacity: 1,
      transition: { staggerChildren: 0.12, delayChildren: 0.2 }
    }
  };

  const fadeUp = {
    hidden: { opacity: 0, y: 40 },
    show: { opacity: 1, y: 0, transition: { duration: 0.8, ease: [0.16, 1, 0.3, 1] } }
  };

  // Run prediction automatically when model changes
  useEffect(() => {
    if (testCount > 0) executePrediction();
  }, [selectedModel]);

  const exportReport = () => {
    const rows = [
      ["Sulfuric Acid Soft-Sensor Report"],
      ["Generated", new Date().toLocaleString()],
      ["Model", selectedModel === '6h' ? '6-Hour Horizon' : 'Daily Horizon'],
      [""],
      ["--- Sensor Readings ---"]
    ];

    Object.entries(activeInputs).forEach(([k, v]) => {
      if (selectedModel === 'daily' && (k === 'DP_lit_1' || k === 'DP_lit_2')) return;
      rows.push([k, v]);
    });

    rows.push(
      [""],
      ["--- Prediction ---"],
      ["Conversion Efficiency (%)", prediction.toFixed(4)],
      [""],
      ["--- Diagnostic Advice ---"]
    );

    if (insights && insights.length > 0) {
      insights.forEach(ins => rows.push([ins.feature, ins.status, ins.message]));
    } else {
      rows.push(["System Normal", "No active warnings or errors."]);
    }

    const csvContent = "data:text/csv;charset=utf-8," + rows.map(e => e.map(item => `"${String(item).replace(/"/g, '""')}"`).join(",")).join("\n");
    const encodedUri = encodeURI(csvContent);
    const link = document.createElement("a");
    link.setAttribute("href", encodedUri);
    link.setAttribute("download", `soft_sensor_report_${new Date().getTime()}.csv`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  // ── Collapsible panel state ──────────────────────────────────────────────
  const [mlopsOpen, setMlopsOpen] = useState(false);
  const [shapOpen,  setShapOpen]  = useState(false);

  if (!boundsReady) {
    return (
      <div className="w-full flex-1 flex flex-col items-center justify-center min-h-[60vh] relative z-10">
        <div className="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 w-64 h-64 bg-neonCyan/10 blur-[80px] rounded-full animate-pulse"></div>
        <motion.div 
          animate={{ rotate: 360 }}
          transition={{ repeat: Infinity, duration: 2, ease: "linear" }}
          className="w-16 h-16 border-2 border-white/10 border-t-neonCyan rounded-full shadow-[0_0_15px_rgba(0,229,255,0.4)] mb-6"
        />
        <h3 className="text-neonCyan font-mono tracking-[0.3em] text-sm uppercase drop-shadow-[0_0_5px_#00e5ff]">
          Initializing Soft-Sensor
        </h3>
        <p className="text-white/40 text-xs mt-2 tracking-widest animate-pulse">
          Syncing thermodynamic bounds...
        </p>
      </div>
    );
  }

  return (
    <>
    <motion.div
      variants={stagger}
      initial="hidden"
      animate="show"
      className="grid grid-cols-1 lg:grid-cols-12 gap-6 w-full flex-1"
    >
      {/* ═══ Left Column: Gauge + Model Selector + Diagnostics ═══ */}
      <motion.div variants={fadeUp} className="lg:col-span-4 flex flex-col gap-6">
        <PredictionGauge efficiency={prediction} />

        {/* ── Model Selector ─────────────────────────────── */}
        <div style={{
          background: 'rgba(255,255,255,0.04)',
          border: '1px solid rgba(255,255,255,0.10)',
          borderRadius: '16px',
          padding: '16px 20px',
          backdropFilter: 'blur(12px)',
        }}>
          <p style={{ color: 'rgba(255,255,255,0.5)', fontSize: '11px', textTransform: 'uppercase', letterSpacing: '0.1em', marginBottom: '10px' }}>{t('modelSelection')}</p>
          <div style={{ display: 'flex', gap: '8px' }}>
            {[['6h', t('model6h'), '#00e5ff'], ['daily', t('modelDaily'), '#b300ff']].map(([val, label, color]) => (
              <button
                key={val}
                onClick={() => setSelectedModel(val)}
                style={{
                  flex: 1,
                  padding: '10px 8px',
                  borderRadius: '10px',
                  border: selectedModel === val ? `1.5px solid ${color}` : '1.5px solid rgba(255,255,255,0.08)',
                  background: selectedModel === val ? `${color}18` : 'transparent',
                  color: selectedModel === val ? color : 'rgba(255,255,255,0.4)',
                  fontSize: '12px',
                  fontWeight: 600,
                  cursor: 'pointer',
                  transition: 'all 0.25s ease',
                  boxShadow: selectedModel === val ? `0 0 16px ${color}33` : 'none',
                  letterSpacing: '0.03em',
                }}
              >{label}</button>
            ))}
          </div>
          <p style={{ color: 'rgba(255,255,255,0.3)', fontSize: '10px', marginTop: '8px' }}>
            {selectedModel === '6h' ? t('desc6h') : t('descDaily')}
          </p>
        </div>

        {/* ── Export Report Button ── */}
        <button
          onClick={exportReport}
          className="w-full flex items-center justify-center gap-2 py-3 rounded-xl bg-white/5 border border-white/10 text-white/70 hover:text-white hover:bg-neonCyan/10 hover:border-neonCyan/50 transition-all duration-300 shadow-[0_0_15px_rgba(0,0,0,0.2)] hover:shadow-[0_0_15px_rgba(0,229,255,0.2)] group"
        >
          <Download size={16} className="text-neonCyan group-hover:drop-shadow-[0_0_8px_#00e5ff] transition-all" />
          <span className="text-xs font-bold uppercase tracking-widest">Export Report (CSV)</span>
        </button>

        <div className="flex-1 min-h-0">
          <DiagnosticPanel insights={insights} />
        </div>
      </motion.div>

      {/* ═══ Right Column: Interactive Sensors + Trend Chart ═══ */}
      <motion.div variants={fadeUp} className="lg:col-span-8 flex flex-col gap-6">
        <SensorGrid activeInputs={activeInputs} onInputChange={handleInputChange} onPredict={executePrediction} selectedModel={selectedModel} />

        {/* ── Holographic Trend Area Chart ── */}
        <div className="glass-panel p-6 md:p-8 flex-1 min-h-[380px] flex flex-col relative group">
          {/* Subtle flare behind chart */}
          <div className="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 w-3/4 h-1/2 bg-neonCyan/5 blur-[120px] rounded-full pointer-events-none group-hover:bg-neonCyan/10 transition-all duration-700"></div>
          
          <div className="flex items-center justify-between mb-6 relative z-10">
            <h2 className="section-title !mb-0">{t('testHistory')}</h2>
            <div className="flex items-center gap-3 bg-white/5 border border-white/10 px-4 py-1.5 rounded-full backdrop-blur-md">
               <span className="text-[9px] uppercase tracking-[0.2em] font-bold text-white/50">{t('targetData')}</span>
               <span className="text-[11px] font-mono font-bold text-neonTeal drop-shadow-[0_0_5px_#00ffb3] flex items-center gap-2">
                 <div className="w-2 h-2 rounded-full bg-neonTeal shadow-[0_0_8px_#00ffb3]"></div>
                 {t('efficiencyPct')}
               </span>
            </div>
          </div>

          <div className="flex-1 w-full min-h-[280px] relative z-10">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={historyData} margin={{ top: 15, right: 15, left: -25, bottom: 0 }}>
                <defs>
                  <linearGradient id="chartGradient" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stopColor="#00e5ff" stopOpacity={0.4} />
                    <stop offset="40%" stopColor="#00ffb3" stopOpacity={0.15} />
                    <stop offset="100%" stopColor="#00e5ff" stopOpacity={0} />
                  </linearGradient>
                  <linearGradient id="lineGradient" x1="0" y1="0" x2="1" y2="0">
                    <stop offset="0%" stopColor="#00ffb3" />
                    <stop offset="50%" stopColor="#00e5ff" />
                    <stop offset="100%" stopColor="#2979ff" />
                  </linearGradient>
                  <filter id="chartGlow">
                    <feGaussianBlur stdDeviation="4" result="blur" />
                    <feMerge>
                      <feMergeNode in="blur" />
                      <feMergeNode in="SourceGraphic" />
                    </feMerge>
                  </filter>
                </defs>
                
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.03)" vertical={false} />

                <XAxis
                  dataKey="time"
                  stroke="rgba(255,255,255,0.2)"
                  tick={{ fill: 'rgba(255,255,255,0.4)', fontSize: 10, fontFamily: 'JetBrains Mono', fontWeight: 600 }}
                  axisLine={false}
                  tickLine={false}
                  interval="preserveStartEnd"
                  tickMargin={12}
                />
                <YAxis
                  domain={([dataMin, dataMax]) => {
                    if (dataMin === dataMax) return [Math.max(0, dataMin - 0.5), Math.min(100, dataMax + 0.5)];
                    return [parseFloat((dataMin - 0.05).toFixed(2)), parseFloat((dataMax + 0.05).toFixed(2))];
                  }}
                  stroke="rgba(255,255,255,0.2)"
                  tick={{ fill: 'rgba(255,255,255,0.4)', fontSize: 10, fontFamily: 'JetBrains Mono', fontWeight: 600 }}
                  axisLine={false}
                  tickLine={false}
                  tickFormatter={(v) => `${v.toFixed(1)}`}
                  tickMargin={10}
                />
                <Tooltip content={<CustomTooltip />} cursor={{ stroke: 'rgba(0, 229, 255, 0.3)', strokeWidth: 1, strokeDasharray: '4 4' }} />
                
                {/* Glow layer */}
                <Area
                  type="monotone"
                  dataKey="efficiency"
                  stroke="none"
                  fillOpacity={1}
                  fill="url(#chartGradient)"
                  isAnimationActive={false}
                  filter="url(#chartGlow)"
                />
                {/* Crisp line layer */}
                <Area
                  type="monotone"
                  dataKey="efficiency"
                  stroke="url(#lineGradient)"
                  strokeWidth={3}
                  fill="none"
                  isAnimationActive={false}
                  dot={(props) => <CustomDot {...props} dataLength={historyData.length} />}
                  activeDot={{ r: 6, fill: '#00e5ff', stroke: '#fff', strokeWidth: 2 }}
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>
      </motion.div>
    </motion.div>

    {/* ═══ Full-Width MLOps Intelligence Panel ═══ */}
    <motion.div
      initial={{ opacity: 0, y: 40 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.9, delay: 0.5, ease: [0.16, 1, 0.3, 1] }}
      className="mt-6"
    >
      {/* ── Collapsible Header ── */}
      <button
        onClick={() => setMlopsOpen(v => !v)}
        style={{
          width: '100%', display: 'flex', alignItems: 'center', gap: '16px',
          background: mlopsOpen
            ? 'rgba(0,229,255,0.06)'
            : 'rgba(255,255,255,0.03)',
          border: `1px solid ${mlopsOpen ? 'rgba(0,229,255,0.25)' : 'rgba(255,255,255,0.08)'}`,
          borderRadius: mlopsOpen ? '16px 16px 0 0' : '16px',
          padding: '18px 24px',
          cursor: 'pointer',
          backdropFilter: 'blur(16px)',
          position: 'relative',
          overflow: 'hidden',
          transition: 'all 0.4s cubic-bezier(0.16,1,0.3,1)',
          boxShadow: mlopsOpen ? '0 0 32px rgba(0,229,255,0.08)' : 'none',
        }}
      >
        {/* Scan-line sweep on hover/open */}
        <motion.div
          animate={mlopsOpen ? { x: ['−100%', '200%'] } : { x: '-100%' }}
          transition={mlopsOpen ? { duration: 1.4, ease: 'easeInOut', repeat: Infinity, repeatDelay: 3 } : {}}
          style={{
            position: 'absolute', top: 0, left: 0, width: '40%', height: '100%',
            background: 'linear-gradient(90deg, transparent, rgba(0,229,255,0.07), transparent)',
            pointerEvents: 'none',
          }}
        />
        {/* Icon */}
        <div style={{
          width: '40px', height: '40px', borderRadius: '12px', flexShrink: 0,
          background: mlopsOpen ? 'rgba(0,229,255,0.12)' : 'rgba(0,229,255,0.06)',
          border: `1px solid ${mlopsOpen ? 'rgba(0,229,255,0.35)' : 'rgba(0,229,255,0.15)'}`,
          display: 'flex', alignItems: 'center', justifyContent: 'center',
          boxShadow: mlopsOpen ? '0 0 16px rgba(0,229,255,0.25)' : 'none',
          transition: 'all 0.4s ease',
        }}>
          <Database style={{ width: '18px', height: '18px', color: '#00e5ff' }} />
        </div>
        {/* Title block */}
        <div style={{ textAlign: 'left', flex: 1 }}>
          <div style={{
            fontSize: '13px', fontWeight: 800, color: '#00e5ff',
            textTransform: 'uppercase', letterSpacing: '0.2em',
            textShadow: mlopsOpen ? '0 0 16px rgba(0,229,255,0.6)' : '0 0 8px rgba(0,229,255,0.3)',
            transition: 'text-shadow 0.4s ease',
          }}>MLOps Intelligence Center</div>
          <div style={{
            fontSize: '10px', color: 'rgba(255,255,255,0.35)',
            textTransform: 'uppercase', letterSpacing: '0.15em', fontWeight: 600, marginTop: '2px',
          }}>ZenML · MLflow · Airflow · Drift Monitor · Model Registry</div>
        </div>
        {/* Status chips */}
        <div style={{ display: 'flex', alignItems: 'center', gap: '10px', marginLeft: 'auto' }}>
          {!mlopsOpen && (
            <motion.div
              animate={{ opacity: [0.4, 1, 0.4] }}
              transition={{ duration: 2, repeat: Infinity, ease: 'easeInOut' }}
              style={{
                display: 'flex', alignItems: 'center', gap: '6px',
                background: 'rgba(0,229,255,0.06)', border: '1px solid rgba(0,229,255,0.2)',
                borderRadius: '20px', padding: '5px 14px',
              }}
            >
              <Cpu style={{ width: '10px', height: '10px', color: '#00e5ff' }} />
              <span style={{ fontSize: '9px', color: '#00e5ff', fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.15em' }}>
                Click to Expand
              </span>
            </motion.div>
          )}
          <div style={{
            display: 'flex', alignItems: 'center', gap: '6px',
            background: 'rgba(0,230,118,0.06)', border: '1px solid rgba(0,230,118,0.2)',
            borderRadius: '20px', padding: '5px 14px',
          }}>
            <div style={{ width: '6px', height: '6px', borderRadius: '50%', background: '#00e676', boxShadow: '0 0 8px #00e676' }} />
            <span style={{ fontSize: '9px', color: '#00e676', fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.1em' }}>Live</span>
          </div>
          {/* Chevron */}
          <motion.div
            animate={{ rotate: mlopsOpen ? 180 : 0 }}
            transition={{ duration: 0.4, ease: [0.16, 1, 0.3, 1] }}
            style={{
              width: '28px', height: '28px', borderRadius: '8px',
              background: 'rgba(255,255,255,0.04)', border: '1px solid rgba(255,255,255,0.08)',
              display: 'flex', alignItems: 'center', justifyContent: 'center',
            }}
          >
            <ChevronDown style={{ width: '14px', height: '14px', color: mlopsOpen ? '#00e5ff' : 'rgba(255,255,255,0.4)' }} />
          </motion.div>
        </div>
      </button>

      {/* ── Animated Panel Body ── */}
      <AnimatePresence initial={false}>
        {mlopsOpen && (
          <motion.div
            key="mlops-body"
            initial={{ height: 0, opacity: 0, scaleY: 0.96 }}
            animate={{ height: 'auto', opacity: 1, scaleY: 1 }}
            exit={{ height: 0, opacity: 0, scaleY: 0.96 }}
            transition={{ duration: 0.55, ease: [0.16, 1, 0.3, 1] }}
            style={{ overflow: 'hidden', transformOrigin: 'top' }}
          >
            <motion.div
              initial={{ y: -12, opacity: 0 }}
              animate={{ y: 0, opacity: 1 }}
              exit={{ y: -12, opacity: 0 }}
              transition={{ duration: 0.45, delay: 0.1, ease: [0.16, 1, 0.3, 1] }}
              style={{
                border: '1px solid rgba(0,229,255,0.15)',
                borderTop: 'none',
                borderRadius: '0 0 16px 16px',
                overflow: 'hidden',
              }}
            >
              <MLOpsPanel
                mlflowInfo={mlflowInfo}
                monitorStats={monitorStats}
                activeInputs={activeInputs}
                selectedModel={selectedModel}
              />
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>
    </motion.div>

    {/* ═══ Full-Width SHAP Explainability Panel ═══ */}
    <motion.div
      initial={{ opacity: 0, y: 40 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.9, delay: 0.65, ease: [0.16, 1, 0.3, 1] }}
      className="mt-6"
    >
      {/* ── Collapsible Header ── */}
      <button
        onClick={() => setShapOpen(v => !v)}
        style={{
          width: '100%', display: 'flex', alignItems: 'center', gap: '16px',
          background: shapOpen
            ? 'rgba(179,0,255,0.06)'
            : 'rgba(255,255,255,0.03)',
          border: `1px solid ${shapOpen ? 'rgba(179,0,255,0.25)' : 'rgba(255,255,255,0.08)'}`,
          borderRadius: shapOpen ? '16px 16px 0 0' : '16px',
          padding: '18px 24px',
          cursor: 'pointer',
          backdropFilter: 'blur(16px)',
          position: 'relative',
          overflow: 'hidden',
          transition: 'all 0.4s cubic-bezier(0.16,1,0.3,1)',
          boxShadow: shapOpen ? '0 0 32px rgba(179,0,255,0.08)' : 'none',
        }}
      >
        {/* Scan-line sweep */}
        <motion.div
          animate={shapOpen ? { x: ['−100%', '200%'] } : { x: '-100%' }}
          transition={shapOpen ? { duration: 1.4, ease: 'easeInOut', repeat: Infinity, repeatDelay: 3 } : {}}
          style={{
            position: 'absolute', top: 0, left: 0, width: '40%', height: '100%',
            background: 'linear-gradient(90deg, transparent, rgba(179,0,255,0.07), transparent)',
            pointerEvents: 'none',
          }}
        />
        {/* Icon */}
        <div style={{
          width: '40px', height: '40px', borderRadius: '12px', flexShrink: 0,
          background: shapOpen ? 'rgba(179,0,255,0.12)' : 'rgba(179,0,255,0.06)',
          border: `1px solid ${shapOpen ? 'rgba(179,0,255,0.35)' : 'rgba(179,0,255,0.15)'}`,
          display: 'flex', alignItems: 'center', justifyContent: 'center',
          boxShadow: shapOpen ? '0 0 16px rgba(179,0,255,0.3)' : 'none',
          transition: 'all 0.4s ease',
        }}>
          <Brain style={{ width: '18px', height: '18px', color: '#b300ff' }} />
        </div>
        {/* Title block */}
        <div style={{ textAlign: 'left', flex: 1 }}>
          <div style={{
            fontSize: '13px', fontWeight: 800, color: '#b300ff',
            textTransform: 'uppercase', letterSpacing: '0.2em',
            textShadow: shapOpen ? '0 0 16px rgba(179,0,255,0.6)' : '0 0 8px rgba(179,0,255,0.3)',
            transition: 'text-shadow 0.4s ease',
          }}>SHAP Feature Attribution</div>
          <div style={{
            fontSize: '10px', color: 'rgba(255,255,255,0.35)',
            textTransform: 'uppercase', letterSpacing: '0.15em', fontWeight: 600, marginTop: '2px',
          }}>Ensemble-Aware Shapley Values · Exact TreeExplainer · Real-Time XAI</div>
        </div>
        {/* Status chips */}
        <div style={{ display: 'flex', alignItems: 'center', gap: '10px', marginLeft: 'auto' }}>
          {!shapOpen && (
            <motion.div
              animate={{ opacity: [0.4, 1, 0.4] }}
              transition={{ duration: 2, repeat: Infinity, ease: 'easeInOut' }}
              style={{
                display: 'flex', alignItems: 'center', gap: '6px',
                background: 'rgba(179,0,255,0.06)', border: '1px solid rgba(179,0,255,0.2)',
                borderRadius: '20px', padding: '5px 14px',
              }}
            >
              <Zap style={{ width: '10px', height: '10px', color: '#b300ff' }} />
              <span style={{ fontSize: '9px', color: '#b300ff', fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.15em' }}>
                Click to Expand
              </span>
            </motion.div>
          )}
          <div style={{
            display: 'flex', alignItems: 'center', gap: '6px',
            background: 'rgba(0,230,118,0.06)', border: '1px solid rgba(0,230,118,0.2)',
            borderRadius: '20px', padding: '5px 14px',
          }}>
            <div style={{ width: '6px', height: '6px', borderRadius: '50%', background: '#00e676', boxShadow: '0 0 8px #00e676' }} />
            <span style={{ fontSize: '9px', color: '#00e676', fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.1em' }}>Real-Time</span>
          </div>
          {/* Chevron */}
          <motion.div
            animate={{ rotate: shapOpen ? 180 : 0 }}
            transition={{ duration: 0.4, ease: [0.16, 1, 0.3, 1] }}
            style={{
              width: '28px', height: '28px', borderRadius: '8px',
              background: 'rgba(255,255,255,0.04)', border: '1px solid rgba(255,255,255,0.08)',
              display: 'flex', alignItems: 'center', justifyContent: 'center',
            }}
          >
            <ChevronDown style={{ width: '14px', height: '14px', color: shapOpen ? '#b300ff' : 'rgba(255,255,255,0.4)' }} />
          </motion.div>
        </div>
      </button>

      {/* ── Animated Panel Body ── */}
      <AnimatePresence initial={false}>
        {shapOpen && (
          <motion.div
            key="shap-body"
            initial={{ height: 0, opacity: 0, scaleY: 0.96 }}
            animate={{ height: 'auto', opacity: 1, scaleY: 1 }}
            exit={{ height: 0, opacity: 0, scaleY: 0.96 }}
            transition={{ duration: 0.55, ease: [0.16, 1, 0.3, 1] }}
            style={{ overflow: 'hidden', transformOrigin: 'top' }}
          >
            <motion.div
              initial={{ y: -12, opacity: 0 }}
              animate={{ y: 0, opacity: 1 }}
              exit={{ y: -12, opacity: 0 }}
              transition={{ duration: 0.45, delay: 0.1, ease: [0.16, 1, 0.3, 1] }}
              style={{
                border: '1px solid rgba(179,0,255,0.15)',
                borderTop: 'none',
                borderRadius: '0 0 16px 16px',
                overflow: 'hidden',
              }}
            >
              <SHAPPanel
                activeInputs={activeInputs}
                selectedModel={selectedModel}
                prediction={prediction}
              />
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>
    </motion.div>
    </>
  );
};

export default Dashboard;
