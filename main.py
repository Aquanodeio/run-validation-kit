"""Run validation: prove GPU, write outputs, exercise the run pipeline."""
import json, os, subprocess
info = {}
try:
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True)
    info["gpu"] = out.strip()
except Exception as e:
    info["gpu"] = f"unavailable: {e}"
import numpy as np
out_dir = os.environ.get("AQ_OUTPUTS_DIR", "/workspace/outputs")
os.makedirs(out_dir, exist_ok=True)
info["numpy"] = np.__version__
info["sum"] = float(np.arange(1000).sum())
with open(os.path.join(out_dir, "result.json"), "w") as f:
    json.dump(info, f, indent=2)
print("RUN OK", json.dumps(info))
