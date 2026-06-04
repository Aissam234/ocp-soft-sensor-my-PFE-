import React, { useRef, useMemo } from 'react';
import { motion } from 'framer-motion';
import {
  Thermometer,
  Gauge,
  Wind,
  Activity,
  Zap,
  BarChart3,
  TrendingUp,
  TrendingDown
} from 'lucide-react';
import { useLanguage } from '../context/LanguageContext';

const container = {
  hidden: { opacity: 0 },
  show: {
    opacity: 1,
    transition: { staggerChildren: 0.05, delayChildren: 0.15 }
  }
};

const item = {
  hidden: { opacity: 0, y: 30, scale: 0.9 },
  show: {
    opacity: 1,
    y: 0,
    scale: 1,
    transition: { duration: 0.6, type: 'spring', stiffness: 200, damping: 20 }
  }
};

// Map sensor keys to icon + accent color (v5: 14 clean SCADA features)
const sensorMeta = {
  'T 1 Entrante de gaz catalyseur':   { icon: Thermometer, accent: '#ff0055', label: 'T1 In (°C)',     min: 350, max: 500, step: 0.1 },
  'T 2 Entrante gaz catalyseur':      { icon: Thermometer, accent: '#ff0055', label: 'T2 In (°C)',     min: 350, max: 500, step: 0.1 },
  'T 4 Entrante de gaz catalyseur':   { icon: Thermometer, accent: '#ff4477', label: 'T4 In (°C)',     min: 350, max: 480, step: 0.1 },
  'P 1 Entrante de gaz catalyseur':   { icon: Gauge,       accent: '#00ffb3', label: 'P1 In (mmCE)',   min: 0,   max: 6000, step: 10 },
  'P 2 Entrante de gaz catalyseur':   { icon: Gauge,       accent: '#00ffb3', label: 'P2 In (mmCE)',   min: 0,   max: 6000, step: 10 },
  'P 3 Entrante de gaz catalyseur':   { icon: Gauge,       accent: '#00ffb3', label: 'P3 In (mmCE)',   min: 0,   max: 5000, step: 10 },
  'P4 Entrante de gaz catalyseur':    { icon: Gauge,       accent: '#00e5ff', label: 'P4 In (mmCE)',   min: 0,   max: 2000, step: 10 },
  'DP_total':                         { icon: BarChart3,   accent: '#ffea00', label: 'ΔP Total (mmCE)',min: 0,   max: 2000, step: 10 },
  'DP_lit_1':                         { icon: BarChart3,   accent: '#ffea00', label: 'ΔP Bed 1',       min: 0,   max: 600,  step: 1  },
  'DP_lit_2':                         { icon: BarChart3,   accent: '#ffaa00', label: 'ΔP Bed 2',       min: 0,   max: 600,  step: 1  },
  'DP_lit_3':                         { icon: BarChart3,   accent: '#ff7700', label: 'ΔP Bed 3',       min: 0,   max: 600,  step: 1  },
  'Cadence':                          { icon: Activity,    accent: '#b300ff', label: 'Cadence (T/j)',   min: 0,   max: 50,   step: 0.1 },
  "Débit d'air":                      { icon: Wind,        accent: '#00e5ff', label: 'Air Flow (Nm³/h)',min: 0,  max: 500000,step: 100 },
  'RPM turbine':                      { icon: Zap,         accent: '#ff0055', label: 'RPM Turbine',    min: 0,   max: 20000, step: 100 },
};

const ONLY_6H_KEYS = new Set(['DP_lit_1', 'DP_lit_2']);  // Daily model explicitly drops these 2 bed sensors

const SensorGrid = ({ activeInputs, onInputChange, onPredict, selectedModel }) => {
  const { t } = useLanguage();
  const isDaily = selectedModel === 'daily';
  const prevValues = useRef({});

  // Filter entries: hide 6h-only fields when Daily model is active
  const entries = Object.entries(activeInputs).filter(([key]) =>
    isDaily ? !ONLY_6H_KEYS.has(key) : true
  );

  const trends = useMemo(() => {
    const result = {};
    entries.forEach(([key, value]) => {
      const prev = prevValues.current[key];
      if (prev !== undefined) {
        const diff = value - prev;
        result[key] = diff > 0 ? 'up' : diff < 0 ? 'down' : 'flat';
      } else {
        result[key] = 'flat';
      }
      prevValues.current[key] = value;
    });
    return result;
  }, [activeInputs]);

  const handlePaste = (e) => {
    e.preventDefault();
    const pasteData = e.clipboardData.getData('text').trim();
    const rawValues = pasteData.split(/\t/).map(v => v.trim());

    // ── CANONICAL SENSOR ORDER (matches both training datasets exactly) ──────
    const SENSOR_KEYS = [
      'T 1 Entrante de gaz catalyseur',   // T1 In (°C)
      'T 2 Entrante gaz catalyseur',      // T2 In (°C)
      'T 4 Entrante de gaz catalyseur',   // T4 In (°C)
      'P 1 Entrante de gaz catalyseur',   // P1 In (mmCE)
      'P 2 Entrante de gaz catalyseur',   // P2 In (mmCE)
      'P 3 Entrante de gaz catalyseur',   // P3 In (mmCE)
      'P4 Entrante de gaz catalyseur',    // P4 In (mmCE)
      'DP_total',                         // ΔP Total (mmCE)
      'DP_lit_1',                         // ΔP Bed 1
      'DP_lit_2',                         // ΔP Bed 2
      'DP_lit_3',                         // ΔP Bed 3
      'Cadence',                          // Cadence (T/j)
      "Débit d'air",                      // Air Flow (Nm³/h)
      'RPM turbine',                      // RPM Turbine
      // Any 15th value = Taux_conv_global → always ignored
    ];

    // ── SMART AUTO-DETECTION: skip Date/label prefix ─────────────────────────
    // T1 is always a temperature 330–550°C. Scan from left to find where it starts.
    const T1_MIN = 330, T1_MAX = 550;
    let dataOffset = -1;
    for (let i = 0; i < rawValues.length; i++) {
      const v = parseFloat(rawValues[i]);
      if (!isNaN(v) && v >= T1_MIN && v <= T1_MAX && rawValues.length - i >= 14) {
        dataOffset = i;
        break;
      }
    }

    if (dataOffset === -1) {
      e.target.value = '❌ Cannot find T1 (expect 330–550°C) — check column order';
      setTimeout(() => { e.target.value = ''; }, 3500);
      return;
    }

    const sensorValues = rawValues.slice(dataOffset);

    // ── PHYSICAL VALIDATION RANGES ────────────────────────────────────────────
    const VALID_RANGES = {
      'T 1 Entrante de gaz catalyseur':  [330, 560],
      'T 2 Entrante gaz catalyseur':     [330, 560],
      'T 4 Entrante de gaz catalyseur':  [330, 560],
      'P 1 Entrante de gaz catalyseur':  [100, 8000],
      'P 2 Entrante de gaz catalyseur':  [100, 7000],
      'P 3 Entrante de gaz catalyseur':  [100, 6000],
      'P4 Entrante de gaz catalyseur':   [50,  3000],
      'DP_total':                        [10,  2000],
      'DP_lit_1':                        [1,   800],
      'DP_lit_2':                        [1,   800],
      'DP_lit_3':                        [1,   800],
      'Cadence':                         [1,   60],
      "Débit d'air":                     [10000, 600000],
      'RPM turbine':                     [1000, 25000],
    };

    let filled = 0;
    const warnings = [];

    SENSOR_KEYS.forEach((key, i) => {
      if (i >= sensorValues.length) return;
      if (activeInputs[key] === undefined) return;
      const num = parseFloat(sensorValues[i]);
      if (isNaN(num)) return;
      const [lo, hi] = VALID_RANGES[key] || [-Infinity, Infinity];
      if (num < lo || num > hi) {
        warnings.push(`${sensorMeta[key]?.label ?? key}: ${num} outside [${lo}–${hi}]`);
      }
      onInputChange(key, num);
      filled++;
    });

    if (filled === 0) {
      e.target.value = '❌ No valid values — check paste format';
      setTimeout(() => { e.target.value = ''; }, 3500);
      return;
    }
    if (warnings.length > 0) {
      e.target.value = `✅ ${filled} filled — ⚠ ${warnings.length} range warning(s)`;
      console.warn('[SensorGrid] Paste range warnings:\n' + warnings.join('\n'));
    } else {
      e.target.value = `✅ ${filled} sensors autofilled perfectly`;
    }
    setTimeout(() => { e.target.value = ''; }, 2800);
  };

  return (
    <div className="glass-panel p-6 md:p-8 relative group overflow-visible">
      {/* Subtle backdrop glow */}
      <div className="absolute top-0 right-1/4 w-1/2 h-1/2 bg-neonViolet/5 blur-[100px] rounded-full pointer-events-none group-hover:bg-neonViolet/10 transition-colors duration-1000"></div>

      <div className="flex items-center justify-between mb-6 relative z-10 flex-wrap gap-4">
        <div className="flex items-center gap-3 flex-wrap">
          <h2 className="section-title !mb-0">{t('manualInputsTitle')}</h2>
          {/* Active input count badge */}
          <span style={{
            background: isDaily ? 'rgba(179,0,255,0.15)' : 'rgba(0,229,255,0.12)',
            border: `1px solid ${isDaily ? 'rgba(179,0,255,0.4)' : 'rgba(0,229,255,0.3)'}`,
            color: isDaily ? '#cc66ff' : '#00e5ff',
            fontSize: '10px', fontWeight: 700, fontFamily: 'monospace',
            padding: '3px 10px', borderRadius: '20px', letterSpacing: '0.08em'
          }}>
            {entries.length} {t('inputsActive')}
          </span>
          {/* DP_lit_1 and DP_lit_2 are hidden in daily mode */}
        </div>

        <div className="flex gap-4 items-center">
          <input 
            type="text" 
            placeholder={t('pastePlaceholder')} 
            onPaste={handlePaste}
            className="bg-darkBg/50 text-white/70 text-xs px-3 py-2 rounded-lg border border-white/10 outline-none focus:border-neonCyan hover:border-white/20 transition-colors placeholder:text-white/30"
            style={{ width: '180px' }}
            title={t('pasteTitleInfo')}
          />

          <div className="flex items-center gap-3 text-[11px] font-mono font-bold text-white/50 bg-white/5 px-4 py-2 rounded-full border border-white/10 backdrop-blur-md shadow-[0_4px_12px_rgba(0,0,0,0.2)] hover:border-white/20 transition-colors">
            <span className="relative flex h-2 w-2">
              <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-neonCyan opacity-75"></span>
              <span className="relative inline-flex rounded-full h-2 w-2 bg-neonCyan drop-shadow-[0_0_5px_#00e5ff]"></span>
            </span>
            {t('manualOverride')}
          </div>
        </div>
      </div>

      <motion.div
        variants={container}
        initial="hidden"
        animate="show"
        className="grid grid-cols-2 md:grid-cols-3 xl:grid-cols-4 gap-4 relative z-10"
      >
        {entries.map(([key, value]) => {
          const meta = sensorMeta[key] || { icon: Activity, accent: '#b300ff', label: key, min: 0, max: 1000, step: 1 };
          const IconComp = meta.icon;
          const trend = trends[key];

          let unit = "";
          if (key.includes("T ")) unit = "°C";
          else if (key.includes("P ") || key.includes("P4")) unit = "mmCE";
          else if (key.includes("DP_")) unit = "mmCE";
          else if (key === "Cadence") unit = "T/j";
          else if (key === "Débit d'air") unit = "Nm³/h";
          else if (key === "RPM turbine") unit = "RPM";

          return (
            <motion.div
              key={key}
              variants={item}
              whileHover={{ 
                y: -5, 
                scale: 1.02,
                boxShadow: `0 10px 30px -10px ${meta.accent}40`,
                borderColor: `${meta.accent}60`
              }}
              className="group/card relative rounded-2xl p-4 transition-all duration-300 overflow-hidden"
              style={{
                background: 'linear-gradient(180deg, rgba(255,255,255,0.03) 0%, rgba(255,255,255,0.01) 100%)',
                border: '1px solid rgba(255, 255, 255, 0.08)',
                backdropFilter: 'blur(10px)',
              }}
            >
              {/* Dynamic flare on hover */}
              <div
                className="absolute inset-0 opacity-0 group-hover/card:opacity-100 transition-opacity duration-500 pointer-events-none"
                style={{
                  background: `radial-gradient(circle at 50% 0%, ${meta.accent}15, transparent 70%)`,
                }}
              />
              {/* Bottom glowing line on hover */}
              <div 
                className="absolute bottom-0 left-0 h-[2px] w-0 group-hover/card:w-full transition-all duration-500 ease-out"
                style={{ backgroundColor: meta.accent, boxShadow: `0 0 10px ${meta.accent}` }}
              />

              <div className="relative z-10">
                <div className="flex items-center justify-between mb-3">
                  <div
                    className="w-8 h-8 rounded-xl flex items-center justify-center border transition-colors duration-300"
                    style={{ 
                      backgroundColor: `${meta.accent}10`,
                      borderColor: `${meta.accent}20`
                    }}
                  >
                    <IconComp
                      className="w-4 h-4 transition-transform duration-500 group-hover/card:rotate-12"
                      style={{ color: meta.accent }}
                    />
                  </div>
                  
                  {/* Trend Indicator */}
                  <div className="flex items-center bg-darkBg/50 p-1.5 rounded-lg border border-white/5">
                    {trend === 'up' && <TrendingUp className="w-3.5 h-3.5 text-neonEmerald drop-shadow-[0_0_2px_#00e676]" />}
                    {trend === 'down' && <TrendingDown className="w-3.5 h-3.5 text-neonRose drop-shadow-[0_0_2px_#ff0055]" />}
                    {trend === 'flat' && <div className="w-3.5 h-[2px] rounded-full bg-white/20" />}
                  </div>
                </div>

                <span
                  className="text-[11px] font-bold text-white/50 uppercase tracking-[0.1em] block mb-2 truncate group-hover/card:text-white/80 transition-colors"
                  title={key}
                >
                  {meta.label}
                </span>

                <div className="relative flex items-center bg-darkBg/30 rounded-lg border border-white/5 group-hover/card:border-white/10 transition-colors overflow-hidden">
                  <input
                    type="number"
                    value={value}
                    onChange={(e) => onInputChange && onInputChange(key, e.target.value)}
                    step={meta.step}
                    className="w-full bg-transparent text-white/90 font-mono font-bold text-lg px-3 py-1.5 outline-none focus:bg-white/5 transition-colors"
                    style={{ textShadow: '0 0 10px rgba(255,255,255,0.2)' }}
                  />
                  <div className="absolute right-3 text-[10px] text-white/30 font-mono pointer-events-none">
                    {unit}
                  </div>
                </div>
              </div>
            </motion.div>
          );
        })}
      </motion.div>

      {/* Holographic Predict Button */}
      <motion.div 
        className="mt-8 flex justify-end relative z-10"
        initial={{ opacity: 0, y: 10 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ delay: 0.5 }}
      >
        <button
          onClick={onPredict}
          className="group relative px-8 py-3 bg-neonCyan/10 hover:bg-neonCyan/20 border border-neonCyan/30 hover:border-neonCyan hover:shadow-[0_0_20px_rgba(0,229,255,0.4)] rounded-xl transition-all duration-300 overflow-hidden flex items-center gap-3"
        >
          <div className="absolute inset-0 w-0 bg-neonCyan/20 group-hover:w-full transition-all duration-500 ease-out" />
          <Zap className="w-5 h-5 text-neonCyan relative z-10 drop-shadow-[0_0_8px_#00e5ff]" />
          <span className="relative z-10 font-bold tracking-widest text-neonCyan uppercase font-mono shadow-black/50 text-shadow-sm drop-shadow-[0_0_8px_rgba(0,229,255,0.8)]">
            Execute Prediction
          </span>
        </button>
      </motion.div>
    </div>
  );
};

export default SensorGrid;
