"""
Core functions for sparse matrix recovery experiments.

Extracted from qsimeon_SparseMatrixRecovery.ipynb.
Contains: activation functions, network generation, dynamics simulation,
weight estimation, and optimization.

WHAT IS "AN EXPERIMENT" IN THIS PROJECT?
=========================================
An experiment is a specific fixed combination of parameters that defines
the problem setting. These parameters are the axes of variation we study:

  - N (num_nodes): size of the network (number of neurons)
  - T (max_timesteps): recording duration per session
  - measurement fraction: fraction of neurons observed per session
  - stim_gain: strength of extrinsic stimulation noise
  - stim_fraction: fraction of neurons receiving stimulation (num_stimulated / N)
  - nonlinearity (phi): transfer function applied to neuron states
  - K (num_sessions): number of recording sessions

One REPETITION of an experiment (num_networks, e.g. 20) means:
  - Draw a fresh random connectivity matrix W (a new random circuit topology)
  - Run K=50 recording sessions, each observing a different random subset
  - Estimate W from those sessions and measure recovery error

The 20 repetitions give error bars over random topologies.
The 50 sessions per topology are necessary for covariance accumulation.

Experiments E1-E8 each vary ONE OR TWO of these parameters while fixing
the rest at the baseline (N=15, T=1000, meas=66%, sigma=1.0, phi=tanh,
33% stimulation, K=50).

The mega sweep (experiments/sweep_config.yaml) varies all axes jointly to
find the optimal experimental design.
"""

import numpy as np
import torch
import networkx as nx
from scipy import sparse
from sklearn.preprocessing import StandardScaler
import joblib


# ============================================================================
# Activation Functions (numpy)
# ============================================================================

def identity(x):
    """Identity activation function."""
    return x


def sigmoid(x):
    """Logistic sigmoid: output in (0,1) with phi(0)=0.5. Related to tanh via sigmoid(x) = (1+tanh(x/2))/2."""
    return 1 / (1 + np.exp(-x))


def relu(x):
    """Rectified Linear Unit (ReLU) activation function."""
    return np.maximum(0, x)


# Map from string names to functions
NONLINEARITIES = {
    "identity": identity,
    "sigmoid": sigmoid,
    "relu": relu,
    "tanh": np.tanh,
}


def get_nonlinearity(name: str):
    """Get a nonlinearity function by name."""
    if name in NONLINEARITIES:
        return NONLINEARITIES[name]
    raise ValueError(f"Unknown nonlinearity: {name}. Options: {list(NONLINEARITIES.keys())}")


# ============================================================================
# PyTorch Activation Layers
# ============================================================================

class AbsoluteActivation(torch.nn.Module):
    """Absolute value activation function for PyTorch models."""

    def forward(self, x):
        """Apply absolute value activation."""
        return torch.abs(x)


# ============================================================================
# Central Pattern Generator (CPG)
# ============================================================================

def generate_chaotic_reservoir(N=100, p=0.1, g=1.3, T=2500, dt=0.1):
    """
    Generate chaotic reservoir dynamics for CPG drive signal.

    Returns:
        chaotic_signal: array of shape (T, N), each row is the state r(t)
    """
    scale = 1.0 / np.sqrt(p * N)
    M_sp = sparse.random(N, N, density=p, data_rvs=np.random.randn)
    M = M_sp.toarray() * g * scale

    x = 0.1 * np.random.randn(N)
    chaotic_signal = []
    for step in range(int(T)):
        r = np.tanh(x)
        dx = -x + M.dot(r)
        x += dt * dx
        chaotic_signal.append(x.copy())
    chaotic_signal = np.array(chaotic_signal)
    scaler = StandardScaler()
    chaotic_signal = scaler.fit_transform(chaotic_signal)
    return chaotic_signal


class RandomNet(torch.nn.Module):
    """
    A randomly initialized neural network that implements a spatiotemporal
    function used as a central pattern generator (CPG).

    The output is periodic in time due to circular shifting of input dimensions,
    modulated by a chaotic reservoir drive signal.
    """

    def __init__(self, input_size, n_layers=3, layer_width=8, gain=1.0, use_chaos=True):
        super().__init__()
        self.input_size = input_size
        self.n_layers = n_layers
        self.layer_width = layer_width
        self.shifts = 0
        self.pi = torch.acos(torch.zeros(1)) * 2
        self.gain = gain
        self.use_chaos = use_chaos
        self.chaos_buffer = generate_chaotic_reservoir(N=max(input_size, 100))

        layers = []
        for i in range(n_layers):
            if i == 0:
                layer = torch.nn.Linear(input_size, layer_width, bias=False)
                torch.nn.init.normal_(layer.weight, mean=0.0, std=(1.0 / input_size) ** 0.5)
            else:
                layer = torch.nn.Linear(layer_width, layer_width, bias=False)
                torch.nn.init.normal_(layer.weight, mean=0.0, std=(1.0 / layer_width) ** 0.5)
            layers.extend([layer, torch.nn.RMSNorm(layer_width), AbsoluteActivation()])

        layer = torch.nn.Linear(layer_width, input_size, bias=False)
        torch.nn.init.normal_(layer.weight, mean=0.0, std=(1.0 / layer_width) ** 0.5)
        layers.extend([layer, torch.nn.Tanh()])
        self.model = torch.nn.Sequential(*layers)

    @torch.no_grad()
    def forward(self, x):
        assert x.shape[-1] == self.input_size, "Input of wrong size"
        x = torch.roll(x, self.shifts, dims=-1)

        if not self.use_chaos:
            t = (self.shifts / (2 * self.pi) + torch.arange(self.input_size)) / self.input_size
            drive = torch.sin(2 * self.pi * t).to(x.dtype).unsqueeze(0)
        else:
            t = self.shifts % len(self.chaos_buffer)
            drive = torch.tensor(self.chaos_buffer[t, :self.input_size]).to(x.dtype).unsqueeze(0)

        self.shifts += 1
        x = torch.nn.functional.rms_norm(x, (x.shape[-1],))
        y = self.model(x)
        output = (y + drive) * self.gain
        return output


def create_cpg_function(state_dim, **kwargs):
    """Creates a CPG function parameterized as a random deep neural network."""
    cpg_net = RandomNet(input_size=state_dim, **kwargs).double()
    cpg_net.eval()
    return cpg_net


def serialize_cpg(cpg_net):
    """Serialize a CPG to a dict of numpy arrays for safe passage through joblib.

    The CPG represents the intrinsic oscillatory drive of a neural circuit.
    It is a property of the circuit topology, NOT of the recording session —
    the same CPG must be used across all sessions for a given topology.
    Serialization allows passing the CPG through joblib's multiprocessing
    without relying on PyTorch pickle, and each worker reconstructs a fresh
    instance (with shifts=0) so sessions have independent time counters.
    """
    return {
        'state_dict': {k: v.cpu().numpy() for k, v in cpg_net.state_dict().items()},
        'chaos_buffer': cpg_net.chaos_buffer.copy(),
        'input_size': cpg_net.input_size,
        'n_layers': cpg_net.n_layers,
        'layer_width': cpg_net.layer_width,
        'gain': cpg_net.gain,
        'use_chaos': cpg_net.use_chaos,
    }


def deserialize_cpg(cpg_config):
    """Reconstruct a CPG from serialized config. Shifts counter starts at 0."""
    net = RandomNet(
        input_size=cpg_config['input_size'],
        n_layers=cpg_config['n_layers'],
        layer_width=cpg_config['layer_width'],
        gain=cpg_config['gain'],
        use_chaos=cpg_config['use_chaos'],
    )
    # Override the randomly-initialized weights and chaos buffer
    # with the saved ones from the topology's CPG
    state_dict = {k: torch.from_numpy(v) for k, v in cpg_config['state_dict'].items()}
    net.load_state_dict(state_dict)
    net.chaos_buffer = cpg_config['chaos_buffer']
    net = net.double()
    net.eval()
    return net


def state_to_cpg(state, cpg_net):
    """Converts a state vector to a CPG drive vector using the provided neural network."""
    if isinstance(state, np.ndarray):
        _state_ = torch.from_numpy(state)
    else:
        _state_ = state
    if _state_.ndim == 1:
        _input_ = _state_.unsqueeze(0)
    else:
        _input_ = _state_
    with torch.no_grad():
        _output_ = cpg_net(_input_).detach()
    cpg = _output_.squeeze(0).numpy()
    return cpg


# ============================================================================
# Spectral Analysis
# ============================================================================

def calculate_spectral_radius(matrix):
    """Calculate the spectral radius of a square matrix."""
    assert matrix.shape[0] == matrix.shape[1], "Input matrix must be square."
    eigenvalues = np.linalg.eigvals(matrix)
    return max(abs(eigenvalues))


def adjust_spectral_radius(matrix, target_radius=1.0):
    """Adjust matrix so that its spectral radius is no more than target_radius."""
    eps = np.finfo(float).eps
    current_radius = calculate_spectral_radius(matrix)
    if current_radius <= target_radius - eps:
        gain = 1.0
    else:
        gain = (target_radius - eps) / current_radius
    return matrix * gain


# ============================================================================
# Network Topology Generation
# ============================================================================

def random_network_topology(num_nodes, non_negative_weights, force_stable, strongly_connected=True):
    """
    Creates a random connected directed network with specified properties.

    Returns:
        connection_weights: (num_nodes, num_nodes) weight matrix where W[i,j] is weight from j to i
        adjacency_matrix: binary adjacency matrix
    """
    density = 0.0
    step = 0.001
    connected = False
    while not connected:
        density = density + step
        density = min(density, 1.0)
        step = 1.1 * step
        step = min(step, 1 - density)
        adjacency_matrix = np.random.choice(
            [0, 1], size=(num_nodes, num_nodes), p=[1 - density, density]
        )
        adjacency_matrix[np.diag_indices(num_nodes)] = 0
        G = nx.from_numpy_array(A=adjacency_matrix.T, create_using=nx.DiGraph)
        if not strongly_connected:
            connected = nx.is_weakly_connected(G)
        else:
            connected = nx.is_strongly_connected(G)

    eps = np.finfo(float).eps
    if non_negative_weights:
        connection_weights = adjacency_matrix * (eps + np.random.rand(num_nodes, num_nodes))
    else:
        connection_weights = adjacency_matrix * (2 * (eps + np.random.rand(num_nodes, num_nodes) - 0.5))

    if force_stable:
        connection_weights = adjust_spectral_radius(connection_weights, target_radius=1.0)

    return connection_weights, adjacency_matrix


# ============================================================================
# Network Simulation
# ============================================================================

def create_network_data(
    session_idx, max_timesteps, num_nodes, num_cpgs, num_measured,
    num_stimulated, fixed_stim, stim_gain, nonlinearity, connection_weights,
    obs_noise_std=0.0, worker_seed=None, cpg_config=None,
):
    """
    Simulate dynamics on a network and return recorded data.

    Args:
        session_idx: index of this network instance
        max_timesteps: number of timesteps to record (after warmup)
        num_nodes: total nodes in network
        num_cpgs: number of CPG nodes
        num_measured: number of measured/observed nodes
        num_stimulated: number of nodes receiving extrinsic stimulation
        fixed_stim: if True, same stimulated nodes for all instances
        stim_gain: std of Gaussian stimulation noise
        nonlinearity: activation function
        connection_weights: (num_nodes, num_nodes) weight matrix
        worker_seed: per-worker random seed for reproducibility with joblib

    Returns:
        dict with all simulation data
    """
    # Seed each worker deterministically so results don't depend on
    # joblib scheduling order.
    if worker_seed is not None:
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)

    assert connection_weights.shape == (num_nodes, num_nodes)

    warmup_timesteps = max_timesteps // 3
    simulation_steps = max_timesteps + warmup_timesteps

    session = f"session{session_idx}"
    network_data = {}
    activity_data = np.zeros((simulation_steps, num_nodes))
    extrinsic_input_matrix = np.zeros_like(activity_data)
    intrinsic_input_matrix = np.zeros_like(activity_data)
    total_input_matrix = np.zeros_like(activity_data)

    cpg_nodes_mask = np.zeros(num_nodes, dtype=bool)
    cpg_nodes_mask[:num_cpgs] = True

    measured_inds = sorted(
        np.random.choice(np.arange(num_nodes), size=num_measured, replace=False)
    )
    measured_nodes_mask = np.zeros(num_nodes, dtype=bool)
    measured_nodes_mask[measured_inds] = True

    spectral_radius = calculate_spectral_radius(connection_weights)
    adjacency_matrix = (np.abs(connection_weights) > 0).astype(int)
    density = np.count_nonzero(adjacency_matrix) / adjacency_matrix.size
    sparsity = 1 - density
    networkx_graph = nx.from_numpy_array(
        A=connection_weights.T, create_using=nx.DiGraph, edge_attr="weight"
    )

    if fixed_stim:
        stim_inds = np.arange(num_nodes)[-num_stimulated:].tolist() if num_stimulated > 0 else []
    else:
        stim_inds = sorted(
            np.random.choice(np.arange(num_nodes), size=num_stimulated, replace=False)
        )
    stim_nodes_mask = np.zeros(num_nodes, dtype=bool)
    stim_nodes_mask[stim_inds] = True

    for t in range(simulation_steps):
        stimulation = np.random.normal(loc=0.0, scale=stim_gain, size=num_nodes)

        if t == 0:
            # CPG is a property of the circuit topology, shared across sessions.
            # Reconstruct from serialized config so each session gets the same
            # oscillator but with an independent time counter (shifts=0).
            if cpg_config is not None:
                cpg_net = deserialize_cpg(cpg_config)
            else:
                cpg_net = create_cpg_function(state_dim=num_nodes)
            extrinsic_drive = np.zeros(num_nodes)
            intrinsic_drive = np.zeros(num_nodes)
            total_input = extrinsic_drive + intrinsic_drive
            state = np.random.uniform(low=-5.0, high=5.0, size=num_nodes)
        else:
            central_pattern = state_to_cpg(state, cpg_net)
            extrinsic_drive = stim_nodes_mask * stimulation
            intrinsic_drive = cpg_nodes_mask * central_pattern
            total_input = extrinsic_drive + intrinsic_drive
            state = connection_weights @ nonlinearity(state) + total_input

        observed = state[measured_inds]
        if obs_noise_std > 0:
            observed = observed + np.random.normal(0, obs_noise_std, observed.shape)
        activity_data[t][measured_inds] = observed
        extrinsic_input_matrix[t] = extrinsic_drive
        intrinsic_input_matrix[t] = intrinsic_drive
        total_input_matrix[t] = total_input

    # Discard warmup
    activity_data = activity_data[warmup_timesteps:]
    extrinsic_input_matrix = extrinsic_input_matrix[warmup_timesteps:]
    intrinsic_input_matrix = intrinsic_input_matrix[warmup_timesteps:]
    total_input_matrix = total_input_matrix[warmup_timesteps:]

    network_data["session"] = session
    network_data["activity_data"] = activity_data
    network_data["max_timesteps"] = max_timesteps
    network_data["num_nodes"] = num_nodes
    network_data["measured_nodes_mask"] = measured_nodes_mask
    network_data["stim_nodes_mask"] = stim_nodes_mask
    network_data["cpg_nodes_mask"] = cpg_nodes_mask
    network_data["connection_weights"] = connection_weights
    network_data["spectral_radius"] = spectral_radius
    network_data["adjacency_matrix"] = adjacency_matrix
    network_data["density"] = density
    network_data["sparsity"] = sparsity
    network_data["networkx_graph"] = networkx_graph
    network_data["extrinsic_input_matrix"] = extrinsic_input_matrix
    network_data["intrinsic_input_matrix"] = intrinsic_input_matrix
    network_data["total_input_matrix"] = total_input_matrix
    network_data["nonlinearity"] = nonlinearity
    network_data["stim_gain"] = stim_gain

    return network_data


def create_multinetwork_dataset(
    num_sessions, max_timesteps, num_nodes, num_cpgs, num_measured,
    num_stimulated, fixed_stim, stim_gain, nonlinearity,
    non_negative_weights, force_stable, obs_noise_std=0.0,
):
    """
    Creates a dataset of multiple network instances with shared connectivity.
    Each instance has different initial conditions and measured/stimulated nodes.

    Args:
        obs_noise_std: Standard deviation of i.i.d. Gaussian observation noise
            added to measured neuron activity (default 0.0 = noiseless).
    """
    assert max_timesteps >= 100
    assert num_nodes >= 2
    assert num_stimulated <= num_nodes
    assert num_cpgs <= num_nodes
    assert num_measured <= num_nodes
    assert num_measured >= 2
    assert callable(nonlinearity)

    connection_weights, _ = random_network_topology(
        num_nodes, non_negative_weights, force_stable
    )

    # Create CPG once per topology — it represents the circuit's intrinsic
    # oscillatory drive, which does not change between recording sessions.
    cpg_net = create_cpg_function(state_dim=num_nodes)
    cpg_config = serialize_cpg(cpg_net)

    # Pre-generate per-worker seeds from parent RNG so results are
    # deterministic regardless of joblib scheduling order.
    worker_seeds = np.random.randint(0, 2**31, size=num_sessions).tolist()

    results = joblib.Parallel(n_jobs=-2, verbose=0)(
        joblib.delayed(create_network_data)(
            session_idx, max_timesteps, num_nodes, num_cpgs,
            num_measured, num_stimulated, fixed_stim, stim_gain,
            nonlinearity, connection_weights, obs_noise_std,
            worker_seed=worker_seeds[session_idx],
            cpg_config=cpg_config,
        )
        for session_idx in range(num_sessions)
    )
    dataset = {res["session"]: res for res in results}
    return dataset


# ============================================================================
# Weight Estimation
# ============================================================================

def estimate_connectivity_weights(num_nodes, multinet_dataset, non_negative_weights=True):
    """
    Estimate connectivity weights from multi-network dataset using
    covariance-based estimator: W_hat = Cov(y_{t+1}, y_t) @ pinv(Cov(y_t, y_t))

    Structural priors applied to ALL estimates (not method-specific):
      (i)  No autapses: W_ii = 0
      (ii) Non-negativity: W_ij >= 0 (when non_negative_weights=True)

    NOTE: This operates on the OBSERVED data y_t (which may include measurement noise).
    When obs_noise_std > 0, y_t = x_t + ε_t, so:
      Cov(y,y) = Cov(x,x) + σ²I  (noise inflates diagonal)
      Cov(y_{t+1}, y_t) = Cov(x_{t+1}, x_t)  (cross-time noise is independent)
    The estimator becomes: W_hat = W * Σ_xx * (Σ_xx + σ²I)^{-1}
    This is equivalent to ridge regression with regularization parameter σ².

    Returns:
        dict with approx_W, true_W, oracle_W, covariance matrices, etc.
    """
    assert multinet_dataset['session0']['connection_weights'].shape == (num_nodes, num_nodes)

    total_mask = np.zeros((num_nodes, num_nodes))
    cov_x = np.zeros((num_nodes, num_nodes))
    cov_dtx = np.zeros((num_nodes, num_nodes))
    cov_phix = np.zeros((num_nodes, num_nodes))
    cov_bx = np.zeros((num_nodes, num_nodes))

    true_W = None
    Adj = None
    phi = None

    num_sessions = len(multinet_dataset)
    for session_idx in range(num_sessions):
        session = f"session{session_idx}"
        network_data = multinet_dataset[session]

        true_W = network_data["connection_weights"]
        Adj = network_data["adjacency_matrix"]
        phi = network_data["nonlinearity"]

        mask = network_data["measured_nodes_mask"].reshape(-1, 1)
        data = network_data["activity_data"]
        inputs = network_data["total_input_matrix"]

        X = data
        n = data.shape[0] - 1
        S = mask @ mask.T
        total_mask += S

        cov_x += ((X[:-1].T @ X[:-1]) / n) * S
        cov_dtx += ((X[1:].T @ X[:-1]) / n) * S
        cov_phix += ((phi(X[:-1]).T @ X[:-1]) / n) * S
        # The simulator writes x_t = W phi(x_{t-1}) + b_t, so x_{t+1} pairs with
        # b_{t+1}: the oracle subtracts Cov(b_{t+1}, x_t).
        cov_bx += ((inputs[1:].T @ X[:-1]) / n) * S

    num_never_obs = (np.diag(total_mask) < 1).sum()
    # Clip minimum to 1 so we can safely divide. Pairs never co-observed
    # get covariance 0 (from the zero-initialized accumulators), which is
    # equivalent to assuming independence — a practical choice for handling
    # partial coverage in real experimental settings where not every pair
    # can be guaranteed to co-occur. With K=50 and 66% measurement, the
    # expected number of unobserved pairs is ~0 (see sampling analysis).
    total_mask = np.clip(total_mask, a_min=1, a_max=None)
    cov_x = np.divide(cov_x, total_mask)
    cov_dtx = np.divide(cov_dtx, total_mask)
    cov_phix = np.divide(cov_phix, total_mask)
    cov_bx = np.divide(cov_bx, total_mask)

    approx_W = cov_dtx @ np.linalg.pinv(cov_x)
    # Structural priors applied uniformly to ALL estimates (not method-specific):
    #   (i)  No autapses: W_ii = 0 — diagonal dominated by autocorrelation
    #   (ii) Non-negativity: W_ij >= 0 — modeling prior for excitatory networks
    np.fill_diagonal(approx_W, 0)
    if non_negative_weights:
        approx_W = np.maximum(approx_W, 0.0)

    oracle_W = (cov_dtx - cov_bx) @ np.linalg.pinv(cov_phix)
    np.fill_diagonal(oracle_W, 0)
    if non_negative_weights:
        oracle_W = np.maximum(oracle_W, 0.0)

    # Diagnostics: condition number and error bound components
    # The estimation error decomposes as:
    #   E = W * [Cov(x,x) - Cov(phi(x),x)] * pinv(Cov(x,x))   [model mismatch]
    #     + Cov(b,x) * pinv(Cov(x,x))                            [input correlation]
    # Error bound: ||E||_F <= ||W||_F * ||Cov_x - Cov_phix||_F * kappa + ||Cov_bx||_F * kappa
    # where kappa = ||pinv(Cov_x)||_2 (inverse of smallest singular value)
    svs = np.linalg.svd(cov_x, compute_uv=False)
    cond_number = svs[0] / max(svs[-1], 1e-15)
    kappa = 1.0 / max(svs[-1], 1e-15)
    model_mismatch = np.linalg.norm(cov_x - cov_phix, "fro")
    input_correlation = np.linalg.norm(cov_bx, "fro")
    error_bound = np.linalg.norm(true_W, "fro") * model_mismatch * kappa + input_correlation * kappa

    return dict(
        approx_W=approx_W, true_W=true_W, oracle_W=oracle_W,
        cov_x=cov_x, cov_dtx=cov_dtx, cov_phix=cov_phix, cov_bx=cov_bx,
        Adj=Adj, phi=phi,
        total_mask=total_mask, num_never_obs=num_never_obs,
        # Diagnostics
        condition_number=cond_number,
        model_mismatch_norm=model_mismatch,
        input_correlation_norm=input_correlation,
        error_bound=error_bound,
    )


# ============================================================================
# VAR Baseline: per-session inversion then element-wise average
# ============================================================================

def per_session_ridge_glm_estimate(num_nodes, multinet_dataset, alpha=1.0, non_negative_weights=True):
    """
    Per-neuron Ridge-regularized GLM (L2 penalty), accumulated element-wise.

    For each neuron i and session k where i is measured:
      w_i^(k) = argmin_w ||x_{i,t+1} - X_{t,M_k} w||^2 + alpha * ||w||^2

    This is the (Sigma_0 + alpha*I)^{-1} Sigma_1 estimate per session,
    genuinely different from both:
      - Our method (pooled covariance, single global inversion)
      - VAR (per-session OLS, no regularization)

    Note: OLS per-neuron (alpha=0) = per-session VAR row-by-row.
    The Ridge penalty (alpha>0) introduces a bias toward zero, analogous
    to our method's implicit regularization but at the per-session level.
    """
    weight_sum = np.zeros((num_nodes, num_nodes))
    weight_count = np.zeros((num_nodes, num_nodes))

    num_sessions = len(multinet_dataset)
    for session_idx in range(num_sessions):
        session = f"session{session_idx}"
        data = multinet_dataset[session]

        measured = np.where(data["measured_nodes_mask"])[0]
        m = len(measured)
        if m < 2:
            continue

        X = data["activity_data"]
        X_obs = X[:, measured]        # T × m
        n = X_obs.shape[0] - 1

        # Ridge normal equations: (X^T X + alpha*I) w = X^T y
        # cov0_k = X^T X / n,  cov1_k_row_i = X^T y_i / n
        cov0_k = X_obs[:-1].T @ X_obs[:-1] / n   # m×m
        cov1_k = X_obs[1:].T @ X_obs[:-1] / n    # m×m

        # Ridge estimate: A_k = cov1_k @ (cov0_k + alpha/n * I)^{-1}
        # (alpha/n because cov0 is already normalized)
        reg = alpha / n
        try:
            A_k = cov1_k @ np.linalg.solve(cov0_k + reg * np.eye(m), np.eye(m))
        except np.linalg.LinAlgError:
            continue
        np.fill_diagonal(A_k, 0)

        for ii, i in enumerate(measured):
            for jj, j in enumerate(measured):
                if i != j:
                    weight_sum[i, j] += A_k[ii, jj]
                    weight_count[i, j] += 1

    count_safe = np.clip(weight_count, 1, None)
    glm_W = weight_sum / count_safe
    np.fill_diagonal(glm_W, 0)
    if non_negative_weights:
        glm_W = np.maximum(glm_W, 0.0)
    return glm_W


def per_session_var_estimate(num_nodes, multinet_dataset, non_negative_weights=True):
    """
    Per-session VAR(1) baseline: invert each session's m×m covariance, then
    average element-wise — the "invert-then-accumulate" strategy.

    Contrast with estimate_connectivity_weights() ("accumulate-then-invert"):
      OUR METHOD:  pool Σ₁ and Σ₀ across sessions → ONE N×N inversion.
                   Leverages full N×N structure; entry Ŵ[i,j] depends on all
                   other pairs through the global matrix inverse.
      THIS METHOD: per-session m×m inversion → element-wise average.
                   Each Ŵ_VAR[i,j] uses only sessions where both i,j observed;
                   no cross-session pooling in the inversion step.

    In the large-K,T limit both converge to the true W. Finite-sample behaviour
    depends on whether pooling the covariances before inversion (ours) or
    averaging post-inversion (VAR) is more efficient — an empirical question
    answered in E2 (ablation study).

    Note: for linear Gaussian data, the per-neuron GLM (OLS) is row-equivalent
    to this VAR, so a single implementation covers both.
    """
    weight_sum = np.zeros((num_nodes, num_nodes))
    weight_count = np.zeros((num_nodes, num_nodes))

    num_sessions = len(multinet_dataset)
    for session_idx in range(num_sessions):
        session = f"session{session_idx}"
        data = multinet_dataset[session]

        measured = np.where(data["measured_nodes_mask"])[0]
        m = len(measured)
        if m < 2:
            continue

        X = data["activity_data"]          # T × N, already warmup-discarded
        X_obs = X[:, measured]             # T × m (observed neurons only)
        n = X_obs.shape[0] - 1

        # Per-session cross and auto covariance on observed neurons
        cov1_k = X_obs[1:].T @ X_obs[:-1] / n   # m×m: Σ̂_{x_{t+1},x_t} for M_k
        cov0_k = X_obs[:-1].T @ X_obs[:-1] / n  # m×m: Σ̂_{x_t,x_t} for M_k

        # Per-session VAR(1) estimate: Â_k = Σ̂₁_k · Σ̂₀_k^{-1}   (m×m inversion)
        try:
            A_k = cov1_k @ np.linalg.pinv(cov0_k)
        except np.linalg.LinAlgError:
            continue
        np.fill_diagonal(A_k, 0)           # no autapses (structural prior)

        # Accumulate into N×N weight grid
        for ii, i in enumerate(measured):
            for jj, j in enumerate(measured):
                if i != j:
                    weight_sum[i, j] += A_k[ii, jj]
                    weight_count[i, j] += 1

    # Element-wise average
    count_safe = np.clip(weight_count, 1, None)
    var_W = weight_sum / count_safe
    np.fill_diagonal(var_W, 0)
    if non_negative_weights:
        var_W = np.maximum(var_W, 0.0)

    return var_W


# ============================================================================
# Projected Gradient Optimization (Granger-causality refinement)
# ============================================================================

def clamp_W_constraints(W, mask_zero_positions, non_negative_weights=True, zero_diagonal=True):
    """Apply sparsity and non-negativity constraints to weight matrix."""
    if zero_diagonal:
        np.fill_diagonal(W, 0.0)
    for (i, j) in mask_zero_positions:
        W[i, j] = 0.0
    if non_negative_weights:
        W = np.maximum(W, 0.0)
    return W


def least_squares_backsolve(W, B, alpha=1e-6):
    """Solve for A such that A @ B ≈ W using ridge regression."""
    n = B.shape[0]
    BBt = B @ B.T
    for i in range(n):
        BBt[i, i] += alpha
    # Use solve instead of inv for numerical stability at large N
    A_new = np.linalg.solve(BBt, (W @ B.T).T).T
    return A_new


def projected_gradient_causal(
    cov_x, cov_dtx, non_negative_weights=True, zero_diagonal=True,
    steps=200, lr=1e-3, subiters=3,
):
    """
    Minimize ||A - A_init||^2 subject to Granger-causality sparsity constraints.

    The Granger step's unique contribution is enforcing non-causality zeros:
      - W[i,j] = 0 where cov_x[i,j] > cov_dtx[i,j] (Granger non-causality)

    Structural priors (no autapses, non-negativity) are applied upstream to ALL
    estimates via estimate_connectivity_weights(). They are re-enforced here for
    consistency but are not specific to the Granger refinement.
    """
    A_init = cov_dtx.copy()
    n = A_init.shape[0]
    B = np.linalg.pinv(cov_x)

    zero_positions = []
    if zero_diagonal:
        zero_positions.extend((i, i) for i in range(n))
    idx = np.argwhere(cov_x > cov_dtx)
    zero_positions.extend((int(i), int(j)) for (i, j) in idx)

    A = A_init.copy()

    for it in range(steps):
        grad = (A - A_init)
        A -= lr * grad

        for _ in range(subiters):
            W = A @ B
            W = clamp_W_constraints(W, zero_positions,
                                    non_negative_weights=non_negative_weights,
                                    zero_diagonal=zero_diagonal)
            A = least_squares_backsolve(W, B)

    W_optimized = A @ B
    A_optimized = A
    return A_optimized, W_optimized


# ============================================================================
# Parameter Resolution
# ============================================================================

def resolve_params(num_nodes, num_cpgs, num_measured, num_stimulated):
    """Resolve sentinel values (-999, 0, 999) for experiment parameters."""
    if num_cpgs is None or num_cpgs < 0:
        num_cpgs = 1
    elif num_cpgs == 0:
        num_cpgs = max(1, int(np.ceil(1 / 6 * num_nodes)))
    elif num_cpgs > num_nodes:
        num_cpgs = int(np.ceil(1 / 3 * num_nodes))

    if num_measured is None or num_measured < 0:
        num_measured = max(2, int(np.ceil(1 / 3 * num_nodes)))
    elif num_measured == 0:
        num_measured = int(np.ceil(2 / 3 * num_nodes))
    elif num_measured > num_nodes:
        num_measured = num_nodes

    if num_stimulated is None or num_stimulated < 0:
        num_stimulated = 1
    elif num_stimulated > num_nodes:
        num_stimulated = int(np.ceil(1 / 3 * num_nodes))

    return num_cpgs, num_measured, num_stimulated
