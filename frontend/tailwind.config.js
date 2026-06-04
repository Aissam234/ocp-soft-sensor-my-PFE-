/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        glass: 'rgba(255, 255, 255, 0.02)',
        glassBorder: 'rgba(255, 255, 255, 0.05)',
        darkBg: '#02040a',
        neonEmerald: '#00e676',
        neonTeal: '#00ffb3',
        neonCyan: '#00e5ff',
        neonAmber: '#ffea00',
        neonRose: '#ff0055',
        neonViolet: '#b300ff',
      },
      fontFamily: {
        sans: ['Outfit', 'system-ui', 'sans-serif'],
        mono: ['JetBrains Mono', 'ui-monospace', 'monospace'],
      },
    },
  },
  plugins: [],
}
