import React, { useMemo } from 'react';
import { motion } from 'framer-motion';
import { useLanguage } from '../context/LanguageContext';

const PredictionGauge = ({ efficiency }) => {
  const { t } = useLanguage();
  const value = efficiency || 0;

  // Next-Gen Color Schemes
  const colorScheme = useMemo(() => {
    if (value >= 99.4) return { main: '#00ffb3', glow: 'rgba(0, 255, 179, 0.5)', label: t('optimalConversion'), ring: 'rgba(0, 255, 179, 0.15)' };
    if (value >= 98.0) return { main: '#00e5ff', glow: 'rgba(0, 229, 255, 0.5)', label: t('nominalEfficiency'), ring: 'rgba(0, 229, 255, 0.15)' };
    if (value >= 95.0) return { main: '#ffea00', glow: 'rgba(255, 234, 0, 0.5)', label: t('efficiencyTarget'), ring: 'rgba(255, 234, 0, 0.15)' };
    return { main: '#ff0055', glow: 'rgba(255, 0, 85, 0.5)', label: t('criticalVariance'), ring: 'rgba(255, 0, 85, 0.15)' };
  }, [value, t]);

  const radius = 85;
  const strokeWidth = 12;
  const circumference = Math.PI * radius; // half circle
  const progress = Math.min(value / 100, 1);
  const dashOffset = circumference * (1 - progress);

  // Generate tactical tick marks
  const ticks = useMemo(() => {
    const tickCount = 28;
    const result = [];
    for (let i = 0; i <= tickCount; i++) {
      const angle = Math.PI + (Math.PI * i) / tickCount;
      const isMajor = i % 4 === 0;
      const length = isMajor ? 12 : 6;
      const innerR = radius - 24;
      const outerR = innerR + length;
      result.push({
        x1: 120 + Math.cos(angle) * innerR,
        y1: 120 + Math.sin(angle) * innerR,
        x2: 120 + Math.cos(angle) * outerR,
        y2: 120 + Math.sin(angle) * outerR,
        isMajor
      });
    }
    return result;
  }, []);

  return (
    <div className="glass-panel p-8 flex flex-col items-center justify-center relative overflow-hidden group min-h-[380px]">
      {/* Intense Core Glow */}
      <div
        className="absolute bottom-[-10%] w-[150%] h-[80%] rounded-[100%] opacity-40 blur-[60px] transition-all duration-1000 ease-in-out pointer-events-none group-hover:scale-110"
        style={{ background: `radial-gradient(ellipse at center, ${colorScheme.glow}, transparent 60%)` }}
      />

      <h2 className="section-title z-10 w-full text-center justify-center mb-6">{t('coreConversionRate')}</h2>

      <div className="relative w-64 h-40 z-10">
        <svg viewBox="0 0 240 140" className="w-full h-full overflow-visible drop-shadow-xl">
          <defs>
            <filter id="gaugeNeonGlow" x="-50%" y="-50%" width="200%" height="200%">
              <feGaussianBlur in="SourceGraphic" stdDeviation="5" result="blur1" />
              <feGaussianBlur in="SourceGraphic" stdDeviation="15" result="blur2" />
              <feMerge>
                <feMergeNode in="blur2" />
                <feMergeNode in="blur1" />
                <feMergeNode in="SourceGraphic" />
              </feMerge>
            </filter>
            <linearGradient id="neonGradient" x1="0" y1="0" x2="1" y2="0">
              <stop offset="0%" stopColor={colorScheme.main} stopOpacity="0.3" />
              <stop offset="100%" stopColor={colorScheme.main} stopOpacity="1" />
            </linearGradient>
            {/* Pattern for background track */}
            <pattern id="trackPattern" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
              <line x1="0" y1="0" x2="0" y2="6" stroke="rgba(255,255,255,0.15)" strokeWidth="2" />
            </pattern>
          </defs>

          {/* Tactical Tick Marks */}
          {ticks.map((tick, i) => (
            <line
              key={i}
              x1={tick.x1} y1={tick.y1}
              x2={tick.x2} y2={tick.y2}
              stroke={tick.isMajor ? 'rgba(255,255,255,0.4)' : 'rgba(255,255,255,0.15)'}
              strokeWidth={tick.isMajor ? 2.5 : 1.5}
              strokeLinecap="round"
              className="drop-shadow-md"
            />
          ))}

          {/* Faint Outer Ring */}
          <path
            d={`M ${120 - radius - 15} 120 A ${radius + 15} ${radius + 15} 0 0 1 ${120 + radius + 15} 120`}
            fill="none"
            stroke="rgba(255, 255, 255, 0.03)"
            strokeWidth="1"
            strokeDasharray="4 4"
          />

          {/* Patterned Background Track */}
          <path
            d={`M ${120 - radius} 120 A ${radius} ${radius} 0 0 1 ${120 + radius} 120`}
            fill="none"
            stroke="url(#trackPattern)"
            strokeWidth={strokeWidth}
            strokeLinecap="butt"
          />
          <path
            d={`M ${120 - radius} 120 A ${radius} ${radius} 0 0 1 ${120 + radius} 120`}
            fill="none"
            stroke="rgba(0,0,0,0.5)"
            strokeWidth={strokeWidth}
            strokeLinecap="butt"
            className="mix-blend-overlay"
          />

          {/* Main Neon Progress Arc */}
          <motion.path
            d={`M ${120 - radius} 120 A ${radius} ${radius} 0 0 1 ${120 + radius} 120`}
            fill="none"
            stroke="url(#neonGradient)"
            strokeWidth={strokeWidth}
            strokeLinecap="round"
            strokeDasharray={circumference}
            initial={{ strokeDashoffset: circumference }}
            animate={{ strokeDashoffset: dashOffset }}
            transition={{ duration: 1.5, ease: [0.16, 1, 0.3, 1] }}
            filter="url(#gaugeNeonGlow)"
          />

          {/* Holographic Needle */}
          {(() => {
            const needleAngle = Math.PI + Math.PI * progress;
            const needleLength = radius - 35;
            const nx = 120 + Math.cos(needleAngle) * needleLength;
            const ny = 120 + Math.sin(needleAngle) * needleLength;
            return (
              <g>
                <motion.line
                  x1={120} y1={120}
                  initial={{ x2: 120 - needleLength, y2: 120 }}
                  animate={{ x2: nx, y2: ny }}
                  transition={{ duration: 1.5, ease: [0.16, 1, 0.3, 1] }}
                  stroke="white"
                  strokeWidth="3"
                  strokeLinecap="round"
                  className="drop-shadow-[0_0_8px_rgba(255,255,255,0.8)]"
                />
                <circle cx={120} cy={120} r={8} fill={colorScheme.main} filter="url(#gaugeNeonGlow)" />
                <circle cx={120} cy={120} r={3} fill="#fff" />
              </g>
            );
          })()}
        </svg>
      </div>

      {/* Holographic Digital Readout */}
      <div className="flex flex-col items-center z-10 -mt-2">
        <motion.div
          className="text-6xl font-extrabold font-mono tracking-tighter drop-shadow-2xl"
          style={{ color: '#fff', textShadow: `0 0 20px ${colorScheme.main}, 0 0 40px ${colorScheme.main}` }}
          key={value.toFixed(2)}
          initial={{ opacity: 0.5, scale: 0.95 }}
          animate={{ opacity: 1, scale: 1 }}
          transition={{ duration: 0.3 }}
        >
          {value.toFixed(2)}
          <span className="text-2xl ml-1.5 opacity-80" style={{ textShadow: 'none' }}>%</span>
        </motion.div>

        <div className="mt-4 flex items-center justify-center">
          <div
            className="px-5 py-2 rounded-full border bg-opacity-20 backdrop-blur-xl relative overflow-hidden"
            style={{
              borderColor: `${colorScheme.main}60`,
              backgroundColor: colorScheme.ring
            }}
          >
            <div className="absolute inset-0 w-[200%] h-full bg-gradient-to-r from-transparent via-white/10 to-transparent -translate-x-[100%] animate-[bg-pan_3s_infinite_linear]" />
            <span
              className="text-[11px] font-bold uppercase tracking-[0.25em] relative z-10"
              style={{ color: colorScheme.main }}
            >
              {colorScheme.label}
            </span>
          </div>
        </div>
      </div>
    </div>
  );
};

export default PredictionGauge;
