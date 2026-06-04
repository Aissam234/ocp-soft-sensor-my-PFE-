"""
Patch Dashboard.jsx to fetch optimal bounds dynamically from the backend
instead of using hardcoded midpoint values.
"""
import re

path = 'frontend/src/components/Dashboard.jsx'
with open(path, encoding='utf-8') as f:
    content = f.read()

# ── 1. Remove the static initialBaseValues block (lines 11-28) ────────────
old_static_block = re.compile(
    r'// Default values.*?const initialBaseValues = \{.*?\};',
    re.DOTALL
)

# ── 2. Replace useState(initialBaseValues) → useState({}) ────────────────
# ── 3. Replace the auto-prediction useEffect with a new one that:
#       (a) fetches /optimal-bounds?model=6h
#       (b) computes midpoints
#       (c) sets activeInputs
#       (d) fires executePrediction

new_content = old_static_block.sub(
    "// Initial sensor values are loaded dynamically from /optimal-bounds at startup.",
    content,
    count=1
)

# Fix the useState initialisation
new_content = new_content.replace(
    "const [activeInputs, setActiveInputs] = useState(initialBaseValues);",
    "const [activeInputs, setActiveInputs] = useState({});\n"
    "  const [boundsReady, setBoundsReady] = useState(false);"
)

# Replace the "Run once on load" useEffect block with the dynamic version
old_initial_effect = (
    "  // Run once on load to populate initial state\n"
    "  useEffect(() => {\n"
    "    executePrediction();\n"
    "  }, [selectedModel]);"
)

new_initial_effect = """\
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
      } catch (err) {
        console.warn('Could not fetch optimal bounds — using empty inputs.', err);
        setBoundsReady(true); // allow prediction anyway
      }
    };
    initFromBounds();
  }, [selectedModel]);

  // Fire the auto-prediction only after bounds have been loaded into activeInputs
  useEffect(() => {
    if (boundsReady && Object.keys(activeInputs).length > 0) {
      executePrediction();
    }
  }, [boundsReady]);"""

new_content = new_content.replace(old_initial_effect, new_initial_effect)

with open(path, 'w', encoding='utf-8') as f:
    f.write(new_content)

# Verify key lines
with open(path, encoding='utf-8') as f:
    lines = f.readlines()

print(f"Total lines: {len(lines)}")
for keyword in ['initFromBounds', 'boundsReady', 'optimal-bounds', 'midpoints']:
    found = [(i+1, l.strip()) for i, l in enumerate(lines) if keyword in l]
    print(f"\n'{keyword}' found at:")
    for ln, text in found:
        print(f"  L{ln}: {text[:90]}")

print("\n[OK] Dashboard.jsx patched successfully.")
