import React from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import Dashboard from './components/Dashboard';
import { useLanguage } from './context/LanguageContext';

function App() {
  const { lang, t, toggleLang } = useLanguage();

  return (
    <div className="min-h-screen bg-darkBg relative overflow-hidden text-white font-sans selection:bg-neonCyan/30">
      {/* Sci-fi Overlays */}
      <div className="vignette-overlay"></div>
      <div className="scanline-overlay"></div>
      <div className="noise-overlay"></div>

      {/* Main Content */}
      <div className="relative z-10 p-4 md:p-6 lg:p-8 min-h-screen flex flex-col max-w-[1800px] mx-auto">
        {/* Holographic Premium Header */}
        <motion.header
          initial={{ opacity: 0, y: -40 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.9, ease: [0.16, 1, 0.3, 1] }}
          className="mb-8 flex flex-col md:flex-row md:items-center justify-between glass-panel px-8 py-5 !rounded-full gap-4"
        >
          <div className="flex items-center gap-5">
            {/* Animated Logo Icon */}
            <motion.div
              className="w-12 h-12 rounded-2xl bg-gradient-to-br from-neonCyan to-neonTeal flex items-center justify-center shadow-glow-teal relative overflow-hidden group"
              whileHover={{ scale: 1.05 }}
              transition={{ type: 'spring', stiffness: 400, damping: 10 }}
            >
              {/* Shimmer sweep inside logo */}
              <div className="absolute inset-0 bg-white/20 -translate-x-[150%] skew-x-[-20deg] group-hover:animate-[shimmer_1.5s_ease-out_infinite]" />
              <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="black" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" className="z-10 mix-blend-screen">
                <path d="M12 2L2 7l10 5 10-5-10-5z" />
                <path d="M2 17l10 5 10-5" />
                <path d="M2 12l10 5 10-5" />
              </svg>
            </motion.div>
            <div>
              <h1 className="text-2xl md:text-3xl font-extrabold tracking-tight holographic-text drop-shadow-[0_0_15px_rgba(0,229,255,0.5)]">
                {t('appTitle')}
              </h1>
              <p className="text-neonCyan/70 text-xs font-bold tracking-[0.3em] uppercase mt-1">
                {t('appSubtitle')}
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-4">
            {/* Live System Status */}
            <motion.div
              initial={{ opacity: 0, scale: 0.9 }}
              animate={{ opacity: 1, scale: 1 }}
              transition={{ delay: 0.5, duration: 0.6 }}
              className="hidden md:flex items-center gap-3 bg-white/[0.03] border border-white/10 px-5 py-2.5 rounded-full backdrop-blur-md"
            >
              <span className="relative flex h-2.5 w-2.5">
                <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-neonEmerald opacity-75"></span>
                <span className="relative inline-flex rounded-full h-2.5 w-2.5 bg-neonEmerald shadow-[0_0_10px_#00e676]"></span>
              </span>
              <span className="text-[11px] font-mono font-bold tracking-[0.15em] text-white/80 uppercase">
                {t('systemStatus')}
              </span>
            </motion.div>

            {/* Language Toggle Button */}
            <motion.button
              whileHover={{ scale: 1.05 }}
              whileTap={{ scale: 0.95 }}
              onClick={toggleLang}
              className="flex items-center justify-center w-10 h-10 rounded-full bg-white/[0.03] border border-white/10 backdrop-blur-md shadow-[0_0_15px_rgba(0,229,255,0.1)] hover:border-neonCyan transition-colors cursor-pointer overflow-hidden relative"
              title="Toggle Language (EN/FR)"
            >
              <AnimatePresence mode="wait">
                <motion.span
                  key={lang}
                  initial={{ opacity: 0, y: 10 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -10 }}
                  transition={{ duration: 0.2 }}
                  className="text-xl leading-none absolute"
                >
                  {lang === 'en' ? '🇺🇸' : '🇫🇷'}
                </motion.span>
              </AnimatePresence>
            </motion.button>
          </div>
        </motion.header>

        <Dashboard />
      </div>
    </div>
  );
}

export default App;
