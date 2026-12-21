"""Why the time-aligned oracle is exact without stimulation: compare sessions' post-warmup trajectories."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent.parent))
from experiments.run_single_rep import one_repetition
for gain in (0.0, 0.1):
    box = {}
    one_repetition(0, 42, num_sessions=50, max_timesteps=1000, num_nodes=15, num_cpgs=5, num_measured=10,
                   num_stimulated=5, stim_gain=gain, nonlinearity_name="tanh", dataset_hook=lambda d: box.setdefault("ds", d))
    ds = box["ds"]; B = [ds[k]["total_input_matrix"] for k in ds]
    diff = max(np.abs(B[k] - B[0]).max() for k in range(1, len(B)))
    late = max(np.abs(B[k][-200:] - B[0][-200:]).max() for k in range(1, len(B)))
    b0 = B[0]; rank = np.linalg.matrix_rank(b0[:, :5], tol=1e-8)
    print(f"gain {gain}: max input difference across sessions {diff:.3e}, last 200 steps {late:.3e}, CPG-input rank {rank}, CPG std {b0[:, :5].std():.3f}")
