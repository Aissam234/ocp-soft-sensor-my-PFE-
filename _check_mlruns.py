import os

mlruns = "mlruns"
if not os.path.exists(mlruns):
    print("mlruns folder does NOT exist!")
else:
    print(f"mlruns found at: {os.path.abspath(mlruns)}")
    for exp_id in sorted(os.listdir(mlruns)):
        exp_path = os.path.join(mlruns, exp_id)
        if not os.path.isdir(exp_path):
            continue
        meta_path = os.path.join(exp_path, "meta.yaml")
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                content = f.read()
            print(f"\n=== Experiment ID: {exp_id} ===")
            print(content[:300])
        runs = [r for r in os.listdir(exp_path)
                if os.path.isdir(os.path.join(exp_path, r)) and r != ".trash"]
        print(f"  Runs found: {len(runs)}")
        for r in runs[:2]:
            rp = os.path.join(exp_path, r, "meta.yaml")
            if os.path.exists(rp):
                with open(rp) as f:
                    print("  --", f.read()[:200])

# Also check mlflow_run_6h.json
for jf in ["mlflow_run_6h.json", "mlflow_run_daily.json"]:
    if os.path.exists(jf):
        with open(jf) as f:
            import json
            data = json.load(f)
        print(f"\n=== {jf} ===")
        print(json.dumps(data, indent=2)[:400])
