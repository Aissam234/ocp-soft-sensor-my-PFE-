import React, { useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import {
  AlertCircle, CheckCircle2, AlertTriangle, Activity,
  Zap, Gauge, Wrench, Wind, Thermometer, ArrowDown, ArrowUp,
  ChevronDown, ChevronUp, Cpu, Shield,
} from 'lucide-react';
import { useLanguage } from '../context/LanguageContext';

/* ═══════════════════════════════════════════════════════════════════════ */
/*  Helpers                                                                */
/* ═══════════════════════════════════════════════════════════════════════ */
// Merged STATUS_CFG inside component to access useLanguage

const SEVERITY_CFG = {
  critical: {
    accent: '#ff0055',
    badge:  { bg: 'rgba(255,0,85,0.12)', border: 'rgba(255,0,85,0.3)', text: '#ff0055' },
    bar:    '#ff0055',
    hover:  { backgroundColor: 'rgba(255,0,85,0.06)', borderColor: 'rgba(255,0,85,0.35)' },
  },
  warning: {
    accent: '#ffe100',
    badge:  { bg: 'rgba(255,225,0,0.10)', border: 'rgba(255,225,0,0.3)', text: '#ffe100' },
    bar:    '#ffe100',
    hover:  { backgroundColor: 'rgba(255,225,0,0.06)', borderColor: 'rgba(255,225,0,0.35)' },
  },
};

/* Pick icon by sensor category */
const issueIcon = (feat = '') => {
  const f = feat.toLowerCase();
  if (f.includes('t 1') || f.includes('t 2') || f.includes('t 4')) return Thermometer;
  if (f.includes('p 1') || f.includes('p 2') || f.includes('p 3') || f.includes('p4')) return Gauge;
  if (f.includes('dp_lit'))  return Zap;
  if (f.includes('dp_total')) return Shield;
  if (f.includes('cadence')) return Wrench;
  if (f.includes('air'))     return Wind;
  if (f.includes('rpm'))     return Activity;
  return Shield;
};


/* ═══════════════════════════════════════════════════════════════════════ */
/*  Value range bar  (where in the optimal window is the current value?)  */
/* ═══════════════════════════════════════════════════════════════════════ */
const RangeBar = ({ value, low, high, accent }) => {
  /* Extended window: show 20% below p10 and 20% above p90 */
  const span   = high - low;
  const extent = span * 1.4;
  const origin = low - span * 0.2;
  const rawPct = ((value - origin) / extent) * 100;
  const pct    = Math.min(Math.max(rawPct, 0), 100);
  const loMark = 14.3;   // 20% of 1.4 = 14.3%
  const hiMark = 85.7;   // 1 - 14.3%  = 85.7%

  return (
    <div style={{ position: 'relative', height: '6px', background: 'rgba(255,255,255,0.06)', borderRadius: '3px', marginTop: '6px' }}>
      {/* Optimal zone highlight */}
      <div style={{
        position:     'absolute',
        left:         `${loMark}%`,
        width:        `${hiMark - loMark}%`,
        top: 0, bottom: 0,
        background:   'rgba(0,230,118,0.15)',
        borderLeft:   '1px dashed rgba(0,230,118,0.4)',
        borderRight:  '1px dashed rgba(0,230,118,0.4)',
        borderRadius: '2px',
      }} />
      {/* Needle */}
      <div style={{
        position:    'absolute',
        left:        `${pct}%`,
        top:         '-3px',
        width:       '12px',
        height:      '12px',
        borderRadius: '50%',
        background:  accent,
        boxShadow:   `0 0 8px ${accent}`,
        transform:   'translateX(-50%)',
        transition:  'left 0.5s cubic-bezier(.16,1,.3,1)',
      }} />
      {/* P10 / P90 labels */}
      <div style={{ position: 'absolute', top: '10px', left: `${loMark}%`, fontSize: '8px', color: 'rgba(0,230,118,0.6)', transform: 'translateX(-50%)' }}>
        {low}
      </div>
      <div style={{ position: 'absolute', top: '10px', left: `${hiMark}%`, fontSize: '8px', color: 'rgba(0,230,118,0.6)', transform: 'translateX(-50%)' }}>
        {high}
      </div>
    </div>
  );
};


/* ═══════════════════════════════════════════════════════════════════════ */
/*  Single issue card                                                      */
/* ═══════════════════════════════════════════════════════════════════════ */
const IssueCard = ({ issue, index }) => {
  const [expanded, setExpanded] = useState(false);
  const sev  = SEVERITY_CFG[issue.severity] || SEVERITY_CFG.warning;
  const Icon = issueIcon(issue.feature);
  const DirIcon = issue.direction === 'TOO LOW' ? ArrowDown : ArrowUp;

  return (
    <motion.div
      key={`${issue.feature}-${index}`}
      initial={{ opacity: 0, x: -16, filter: 'blur(4px)' }}
      animate={{ opacity: 1, x: 0,   filter: 'blur(0px)' }}
      exit={{ opacity: 0, x: 16, filter: 'blur(4px)' }}
      transition={{ delay: index * 0.07, duration: 0.45, ease: [0.16, 1, 0.3, 1] }}
      layout
      style={{
        position:     'relative',
        borderRadius: '12px',
        background:   'rgba(255,255,255,0.025)',
        border:       '1px solid rgba(255,255,255,0.07)',
        overflow:     'hidden',
        cursor:       'pointer',
        transition:   'background 0.25s, border-color 0.25s',
      }}
      whileHover={sev.hover}
      onClick={() => setExpanded(e => !e)}
    >
      {/* Left severity bar */}
      <div style={{
        position:  'absolute',
        left: 0, top: 0, bottom: 0,
        width:     '3px',
        background: sev.accent,
        boxShadow:  `0 0 8px ${sev.accent}`,
      }} />

      {/* Header row */}
      <div style={{ display: 'flex', alignItems: 'flex-start', gap: '12px', padding: '12px 12px 10px 16px' }}>
        {/* Icon */}
        <div style={{
          flexShrink: 0, width: '32px', height: '32px',
          borderRadius: '8px',
          background:   `${sev.accent}14`,
          border:       `1px solid ${sev.accent}30`,
          display: 'flex', alignItems: 'center', justifyContent: 'center',
          marginTop: '1px',
        }}>
          <Icon style={{ width: '15px', height: '15px', color: sev.accent }} />
        </div>

        {/* Feature name + badges */}
        <div style={{ flex: 1, minWidth: 0 }}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '6px', marginBottom: '4px' }}>
            {/* Label */}
            <span style={{ fontSize: '12px', fontWeight: 700, color: '#fff', letterSpacing: '0.02em', lineHeight: 1.2 }}>
              {issue.label || issue.feature}
            </span>
            {/* Severity + direction badges */}
            <div style={{ display: 'flex', gap: '5px', flexShrink: 0 }}>
              <span style={{
                fontSize: '9px', fontWeight: 800, textTransform: 'uppercase', letterSpacing: '0.08em',
                padding: '2px 8px', borderRadius: '4px',
                background: sev.badge.bg, border: `1px solid ${sev.badge.border}`, color: sev.badge.text,
              }}>
                {issue.severity}
              </span>
              <span style={{
                display: 'flex', alignItems: 'center', gap: '3px',
                fontSize: '9px', fontWeight: 800, textTransform: 'uppercase', letterSpacing: '0.08em',
                padding: '2px 8px', borderRadius: '4px',
                background: `${sev.accent}14`, border: `1px solid ${sev.accent}30`, color: sev.accent,
              }}>
                <DirIcon style={{ width: '9px', height: '9px' }} />
                {issue.direction}
              </span>
            </div>
          </div>

          {/* Current value readout */}
          <div style={{ display: 'flex', alignItems: 'baseline', gap: '6px' }}>
            <span style={{ fontSize: '18px', fontWeight: 900, fontFamily: 'monospace', color: sev.accent, textShadow: `0 0 12px ${sev.accent}` }}>
              {issue.value}
            </span>
            <span style={{ fontSize: '11px', color: 'rgba(255,255,255,0.4)', fontFamily: 'monospace' }}>
              {issue.unit}
            </span>
            <span style={{ fontSize: '10px', color: 'rgba(255,255,255,0.28)', marginLeft: '4px' }}>
              optimal: {issue.low}–{issue.high} {issue.unit}
            </span>
          </div>

          {/* Range bar */}
          <RangeBar value={issue.value} low={issue.low} high={issue.high} accent={sev.accent} />
        </div>

        {/* Expand toggle */}
        <div style={{ color: 'rgba(255,255,255,0.3)', flexShrink: 0, paddingTop: '6px' }}>
          {expanded
            ? <ChevronUp  style={{ width: '14px', height: '14px' }} />
            : <ChevronDown style={{ width: '14px', height: '14px' }} />
          }
        </div>
      </div>

      {/* Expanded details */}
      <AnimatePresence>
        {expanded && (
          <motion.div
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: 'auto', opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={{ duration: 0.3, ease: [0.16, 1, 0.3, 1] }}
            style={{ overflow: 'hidden' }}
          >
            <div style={{
              margin: '0 12px 12px 16px',
              borderRadius: '8px',
              background: 'rgba(0,0,0,0.25)',
              border: '1px solid rgba(255,255,255,0.07)',
              overflow: 'hidden',
            }}>
              {/* Causes */}
              <div style={{ padding: '10px 14px', borderBottom: '1px solid rgba(255,255,255,0.06)' }}>
                <div style={{ fontSize: '9px', fontWeight: 700, color: '#ffe100', textTransform: 'uppercase', letterSpacing: '0.15em', marginBottom: '5px' }}>
                  ⚠ Probable Causes
                </div>
                <p style={{ margin: 0, fontSize: '11.5px', color: 'rgba(255,255,255,0.7)', lineHeight: 1.65 }}>
                  {issue.causes || issue.advice}
                </p>
              </div>
              {/* Corrective action */}
              <div style={{ padding: '10px 14px' }}>
                <div style={{ fontSize: '9px', fontWeight: 700, color: '#00e5ff', textTransform: 'uppercase', letterSpacing: '0.15em', marginBottom: '5px' }}>
                  ✦ Corrective Action
                </div>
                <p style={{ margin: 0, fontSize: '11.5px', color: 'rgba(255,255,255,0.85)', lineHeight: 1.65 }}>
                  {issue.action || issue.advice}
                </p>
              </div>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </motion.div>
  );
};


/* ═══════════════════════════════════════════════════════════════════════ */
/*  Main DiagnosticPanel                                                   */
/* ═══════════════════════════════════════════════════════════════════════ */
const DiagnosticPanel = ({ insights }) => {
  const { t } = useLanguage();

  const STATUS_CFG = {
    Green: {
      color:  '#00e676',
      bg:     'rgba(0,230,118,0.06)',
      border: 'rgba(0,230,118,0.28)',
      shadow: '0 0 24px rgba(0,230,118,0.15)',
      Icon:   CheckCircle2,
      label:  t('optimalState'),
    },
    Yellow: {
      color:  '#ffe100',
      bg:     'rgba(255,225,0,0.06)',
      border: 'rgba(255,225,0,0.28)',
      shadow: '0 0 24px rgba(255,225,0,0.15)',
      Icon:   AlertTriangle,
      label:  t('warningState'),
    },
    Red: {
      color:  '#ff0055',
      bg:     'rgba(255,0,85,0.06)',
      border: 'rgba(255,0,85,0.28)',
      shadow: '0 0 24px rgba(255,0,85,0.2)',
      Icon:   AlertCircle,
      label:  t('redState'),
    },
  };

  /* Loading / initialising */
  if (!insights) {
    return (
      <div className="glass-panel p-6 md:p-8 flex flex-col h-full items-center justify-center relative overflow-hidden group">
        <div className="absolute inset-0 bg-neonCyan/5 opacity-0 group-hover:opacity-100 transition-opacity duration-1000" />
        <motion.div
          animate={{ rotate: 360 }}
          transition={{ duration: 3, repeat: Infinity, ease: 'linear' }}
          className="relative w-12 h-12 flex items-center justify-center mb-4"
        >
          <div className="absolute inset-0 border-2 border-white/5 border-t-neonCyan rounded-full" />
          <div className="absolute inset-2 border-2 border-white/5 border-b-neonTeal rounded-full opacity-70" />
          <Cpu className="w-4 h-4 text-neonCyan/50" />
        </motion.div>
        <span className="text-white/40 text-xs font-bold tracking-[0.2em] uppercase">Initializing Neural Matrix...</span>
      </div>
    );
  }

  const { status, message, issues = [] } = insights;
  const cfg        = STATUS_CFG[status] || STATUS_CFG.Yellow;
  const StatusIcon = cfg.Icon;
  const critical   = issues.filter(i => i.severity === 'critical');
  const warnings   = issues.filter(i => i.severity === 'warning');

  return (
    <div className="glass-panel p-6 md:p-8 flex flex-col h-full relative group">
      <div className="absolute top-0 right-0 w-32 h-32 bg-neonCyan/5 blur-[80px] rounded-full pointer-events-none" />

      <h2 className="section-title">{t('diagnosticEngineTitle')}</h2>

      {/* ── Status header ──────────────────────────────────────────────── */}
      <motion.div
        key={status}
        initial={{ opacity: 0, y: -10, scale: 0.98 }}
        animate={{ opacity: 1, y: 0,   scale: 1 }}
        transition={{ duration: 0.6, ease: [0.16, 1, 0.3, 1] }}
        style={{
          borderRadius:    '14px',
          padding:         '14px 16px',
          marginBottom:    '18px',
          position:        'relative',
          overflow:        'hidden',
          backdropFilter:  'blur(12px)',
          backgroundColor: cfg.bg,
          border:          `1px solid ${cfg.border}`,
          boxShadow:       cfg.shadow,
        }}
      >
        {/* left accent bar */}
        <div style={{ position: 'absolute', left: 0, top: 0, bottom: 0, width: '3px', background: cfg.color, boxShadow: `0 0 10px ${cfg.color}` }} />
        <div style={{ paddingLeft: '8px', display: 'flex', alignItems: 'flex-start', gap: '12px' }}>
          <div style={{ position: 'relative', flexShrink: 0 }}>
            <div style={{ position: 'absolute', inset: 0, filter: 'blur(8px)', opacity: 0.6, background: cfg.color, borderRadius: '50%' }} />
            <StatusIcon style={{ width: '22px', height: '22px', color: cfg.color, position: 'relative', zIndex: 1 }} />
          </div>
          <div style={{ flex: 1, minWidth: 0 }}>
            <div style={{ fontSize: '10px', fontWeight: 800, textTransform: 'uppercase', letterSpacing: '0.25em', color: cfg.color, textShadow: `0 0 10px ${cfg.color}`, marginBottom: '4px' }}>
              {cfg.label}
            </div>
            <p style={{ margin: 0, fontSize: '12.5px', color: 'rgba(255,255,255,0.82)', lineHeight: 1.55 }}>
              {status === 'Green' ? t('runningEfficiently') : status === 'Yellow' ? t('suboptimalConditions') : t('factoryShutdownDetected')}
            </p>
          </div>
          {/* Summary chips */}
          {issues.length > 0 && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '4px', flexShrink: 0 }}>
              {critical.length > 0 && (
                <span style={{ fontSize: '9px', fontWeight: 800, color: '#ff0055', background: 'rgba(255,0,85,0.12)', border: '1px solid rgba(255,0,85,0.3)', borderRadius: '4px', padding: '2px 8px', textTransform: 'uppercase', letterSpacing: '0.08em' }}>
                  {critical.length} CRITICAL
                </span>
              )}
              {warnings.length > 0 && (
                <span style={{ fontSize: '9px', fontWeight: 800, color: '#ffe100', background: 'rgba(255,225,0,0.10)', border: '1px solid rgba(255,225,0,0.3)', borderRadius: '4px', padding: '2px 8px', textTransform: 'uppercase', letterSpacing: '0.08em' }}>
                  {warnings.length} WARNING
                </span>
              )}
            </div>
          )}
        </div>
      </motion.div>

      {/* ── Action Items label ─────────────────────────────────────────── */}
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '10px' }}>
        <span style={{ fontSize: '9px', fontWeight: 700, color: 'rgba(255,255,255,0.35)', textTransform: 'uppercase', letterSpacing: '0.3em', display: 'flex', alignItems: 'center', gap: '6px' }}>
          <span style={{ width: '4px', height: '4px', borderRadius: '50%', background: 'rgba(255,255,255,0.35)', display: 'inline-block' }} />
          Action Items
        </span>
        {issues.length > 0 && (
          <span style={{ fontSize: '9px', fontFamily: 'monospace', fontWeight: 800, color: '#ff0055', textShadow: '0 0 6px rgba(255,0,85,0.8)', border: '1px solid rgba(255,0,85,0.3)', padding: '2px 8px', borderRadius: '5px', background: 'rgba(255,0,85,0.08)' }}>
            {issues.length} DETECTED
          </span>
        )}
      </div>

      {/* ── Issue list ─────────────────────────────────────────────────── */}
      <div style={{ flex: 1, overflowY: 'auto', minHeight: 0, paddingRight: '4px' }}>
        <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
          <AnimatePresence mode="popLayout">

            {/* Critical first, then warnings */}
            {[...critical, ...warnings].map((issue, idx) => (
              <IssueCard key={`${issue.feature}-${idx}`} issue={issue} index={idx} />
            ))}

            {/* All-clear state */}
            {issues.length === 0 && (
              <motion.div
                initial={{ opacity: 0, scale: 0.95 }}
                animate={{ opacity: 1, scale: 1 }}
                style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', padding: '40px 0', textAlign: 'center' }}
              >
                <div style={{ position: 'relative', width: '64px', height: '64px', display: 'flex', alignItems: 'center', justifyContent: 'center', marginBottom: '16px' }}>
                  <div style={{ position: 'absolute', inset: 0, borderRadius: '50%', border: '1px solid rgba(0,230,118,0.4)', animation: 'ping 2s ease-in-out infinite', opacity: 0.2 }} />
                  <div style={{ width: '64px', height: '64px', borderRadius: '50%', background: 'rgba(0,230,118,0.06)', border: '1px solid rgba(0,230,118,0.2)', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
                    <CheckCircle2 style={{ width: '28px', height: '28px', color: '#00e676', filter: 'drop-shadow(0 0 8px rgba(0,230,118,0.8))' }} />
                  </div>
                </div>
                <span style={{ fontSize: '12.5px', color: 'rgba(255,255,255,0.5)', lineHeight: 1.65, maxWidth: '220px' }}>
                  All parameters stabilized.<br />System operating at peak efficiency.
                </span>
              </motion.div>
            )}

          </AnimatePresence>
        </div>
      </div>

      {/* ── Hint for users ─────────────────────────────────────────────── */}
      {issues.length > 0 && (
        <div style={{ marginTop: '12px', paddingTop: '10px', borderTop: '1px solid rgba(255,255,255,0.05)' }}>
          <p style={{ margin: 0, fontSize: '10px', color: 'rgba(255,255,255,0.28)', textAlign: 'center', letterSpacing: '0.05em' }}>
            Click any alert to expand causes &amp; corrective actions
          </p>
        </div>
      )}
    </div>
  );
};

export default DiagnosticPanel;
