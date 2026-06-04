"""Patch Dashboard.jsx: replace the stale initialBaseValues block with new midpoints."""
import re

path = r'frontend\src\components\Dashboard.jsx'
with open(path, encoding='utf-8') as f:
    content = f.read()

new_block = """// Default values = midpoints of NEW P10/P90 optimal bounds (regenerated from 4,279-row dataset)
// This ensures the app opens in a Green (optimal) state on first launch.
const initialBaseValues = {
  'T 1 Entrante de gaz catalyseur': 414.1,   // P10=409.9   P90=418.3
  'T 2 Entrante gaz catalyseur':    436.6,   // P10=431.0   P90=442.1
  'T 4 Entrante de gaz catalyseur': 406.6,   // P10=389.5   P90=423.7
  'P 1 Entrante de gaz catalyseur': 3895.5,  // P10=2896.8  P90=4894.3
  'P 2 Entrante de gaz catalyseur': 3350.4,  // P10=2486.0  P90=4214.7
  'P 3 Entrante de gaz catalyseur': 2883.4,  // P10=2109.2  P90=3657.5
  'P4 Entrante de gaz catalyseur':  760.7,   // P10=533.9   P90=987.5
  'DP_total':  539.9,  // P10=407.8  P90=671.9
  'DP_lit_1':  174.3,  // P10=135.2  P90=213.5
  'DP_lit_2':  154.2,  // P10=114.3  P90=194.1
  'DP_lit_3':  114.7,  // P10=90.1   P90=139.3
  'Cadence':    16.4,  // P10=14.0   P90=18.7
  "\u00c3\u00a9bit d'air": 194648.7,  // P10=162068  P90=227229
  'RPM turbine':  11331.7,  // P10=9844.9  P90=12818.6
};"""

# Match from the comment line through the closing brace
pattern = r'// Default values = midpoints.*?const initialBaseValues = \{.*?\};'
new_content, n = re.subn(pattern, new_block, content, count=1, flags=re.DOTALL)

if n == 0:
    print("Pattern NOT found — trying a simpler match...")
    # Fall back: match just the const block
    pattern2 = r'const initialBaseValues = \{.*?\};'
    new_block2 = new_block.split('\n', 2)[2]  # strip the comment lines
    new_content, n = re.subn(pattern2, new_block2, content, count=1, flags=re.DOTALL)

if n > 0:
    with open(path, 'w', encoding='utf-8') as f:
        f.write(new_content)
    print(f"[OK] Patched successfully ({n} replacement).")
else:
    print("[FAIL] Could not find pattern to replace.")
    # Print context around line 11-28 to debug
    lines = content.splitlines()
    for i, line in enumerate(lines[10:30], start=11):
        print(f"  L{i}: {repr(line)}")
