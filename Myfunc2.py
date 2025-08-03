import strawberryfields as sf
from strawberryfields.ops import Ket
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from numpy.linalg import multi_dot
from scipy.linalg import block_diag
from itertools import product
from math import factorial,pi
import itertools
import gym
from gym import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from strawberryfields.ops import BSgate, Rgate, MeasureFock, Fock
from collections import Counter
from bayes_opt import BayesianOptimization

def build_parametrized_circuit(gate_sequence, param_sequence, n_modes):
    prog = sf.Program(n_modes)
    param_idx = 0
    with prog.context as q:
        for gate, wires in gate_sequence:
            try:
                if gate == "BS":
                    theta, phi = param_sequence[param_idx], param_sequence[param_idx + 1]
                    BSgate(theta, phi) | (q[wires[0]], q[wires[1]])
                    param_idx += 2
                elif gate == "PS":
                    theta = param_sequence[param_idx]
                    Rgate(theta) | q[wires[0]]
                    param_idx += 1
            except:
                return None
    eng = sf.Engine("gaussian")
    try:
        result = eng.run(prog)
        return result.state.cov()[:n_modes, :n_modes]  # Use reduced covariance for inspection
    except:
        return None

def get_trine_state_vector(k, cutoff=2):
    """
    Returns the flattened 2-mode Fock vector for the k-th trine state.
    
    Args:
        k (int): 1, 2, or 3 — index of the trine state
        cutoff (int): Fock cutoff dimension (should be ≥2)

    Returns:
        np.ndarray: flattened ket vector for Strawberry Fields `Ket` operator
    """
    if k not in [1, 2, 3]:
        raise ValueError("k must be 1, 2, or 3")
    
    theta = 2 * np.pi * (k - 1) / 3
    # Dual-rail encoding: a|1,0⟩ + b|0,1⟩
    a = np.cos(theta)
    b = np.sin(theta)

    # Create a 2-mode Fock state array
    ket = np.zeros((cutoff, cutoff), dtype=complex)
    ket[1, 0] = a  # |1,0>
    ket[0, 1] = b  # |0,1>
    return ket.flatten()

def create_trine_state_sf(k, cutoff=2):
    """
    Create the k-th trine state using Strawberry Fields dual-rail encoding.

    Returns:
        state: Strawberry Fields backend state object
    """
    eng = sf.Engine("fock", backend_options={"cutoff_dim": cutoff})
    prog = sf.Program(2)

    ket_vector = get_trine_state_vector(k, cutoff)

    with prog.context as q:
        Ket(ket_vector) | q

    return eng.run(prog).state

def make_UBS_layer(BSunitaries, mode_indices, n_modes):
    """
    Create a block-diagonal unitary for a beamsplitter layer.

    Parameters:
    - BSunitaries: list of 2x2 unitary numpy arrays
    - mode_indices: list of mode pairs where each BS acts, e.g., [(0,1), (2,3)]
    - n_modes: total number of modes (defines matrix size)

    Returns:
    - A full n_modes x n_modes unitary matrix with BSunitaries applied on mode_indices
    """
    U = np.eye(n_modes, dtype=complex)

    for bs_idx, (i, j) in enumerate(mode_indices):
        BS = BSunitaries[bs_idx]
        # Create identity matrix
        temp = np.eye(n_modes, dtype=complex)
        # Apply BS on modes i and j (2x2 rotation)
        temp[np.ix_([i,j], [i,j])] = BS
        # Multiply this BS into the global matrix
        U = temp @ U

    return U
def perm_ryser(A):
    """Compute permanent using Ryser’s algorithm."""
    n = A.shape[0]
    total = 0
    for z_bits in product([0, 1], repeat=n):
        if sum(z_bits) == 0:
            continue
        z = np.array(z_bits, dtype=int)
        S = np.where(z)[0]
        parity = (-1) ** (n - len(S))
        row_sum = np.prod(np.dot(A[:, S], np.ones(len(S))))
        total += parity * row_sum
    return total

def generate_fock_states(n_modes, n_photons):
    """Generate all valid Fock states with n_photons across n_modes."""
    def rec(n, k, path=[]):
        if k == 1:
            yield path + [n]
        else:
            for i in range(n + 1):
                yield from rec(n - i, k - 1, path + [i])
    return list(rec(n_photons, n_modes))

def boson_sampling_prob(U, input_state, tol=1e-12, return_results=False, normalize=True):
    """
    Simulate boson sampling by computing probabilities for all valid output states.

    Parameters:
        U: unitary matrix (n_modes x n_modes)
        input_state: list of photon counts per mode (e.g., [1, 1, 0])
        tol: numerical tolerance for skipping near-zero outputs
        return_results: if True, returns (labels, probs) instead of printing
        normalize: if True, normalizes probabilities to sum to 1 (default: True)

    Returns:
        (labels, probs) if return_results=True, otherwise prints probabilities
    """
    n_modes = len(input_state)
    n_photons = sum(input_state)

    output_states = generate_fock_states(n_modes, n_photons)
    labels, probs = [], []

    for output_state in output_states:
        # Repeat rows and columns according to output and input occupation
        U_sub = U[np.repeat(np.arange(n_modes), output_state), :]
        U_sub = U_sub[:, np.repeat(np.arange(n_modes), input_state)]

        # Compute permanent
        perm_val = perm_ryser(U_sub)

        # Normalize by input/output factorial terms
        norm = np.prod([factorial(n) for n in input_state]) * \
               np.prod([factorial(n) for n in output_state])
        prob = (np.abs(perm_val) ** 2) / norm if norm > 0 else 0

        if prob > tol:
            labels.append("".join(map(str, output_state)))
            probs.append(prob)

    # normalization to ensure total probability = 1
    if normalize:
        total = sum(probs)
        if total > 0:
            probs = [p / total for p in probs]

    if return_results:
        return labels, probs
    else:
        print(f"Input state: {input_state}\n")
        print("Output probabilities:")
        for l, p in zip(labels, probs):
            print(f"Output {l}:  P = {p:.6f}")


def make_phase_unitary(Rarg):
    """
    Construct a diagonal unitary matrix that applies a phase shift e^{iθ}
    to each mode, given a list of phase angles.
    
    Parameters:
        Rarg: list or NumPy array of real phase angles (in radians)
    
    Returns:
        Uphase: diagonal unitary matrix (complex NumPy array)
    """
    Rarg = np.array(Rarg)
    return np.diag(np.exp(1j * Rarg))

def plot_boson_sampling_prob(U, input_state, tol=1e-12):
    """
    Plot output probabilities using boson_sampling_prob.
    """
    labels, probs = boson_sampling_prob(U, input_state, tol=tol, return_results=True)
    
    if labels:
        plt.figure(figsize=(8, 5))
        plt.bar(labels, probs)
        plt.title(f"Boson Sampling Output Probabilities\nInput: {input_state}")
        plt.xlabel("Output Fock State")
        plt.ylabel("Probability")
        plt.grid(True)
        plt.tight_layout()
        plt.show()
    else:
        print("No significant probabilities found above the given tolerance.")
def simulate_with_strawberryfields(gate_sequence, params, input_state, cutoff=3):
    import strawberryfields as sf
    from strawberryfields.ops import BSgate, Fock, Rgate
    import matplotlib.pyplot as plt
    import numpy as np

    n_modes = len(input_state)

    # Build circuit
    prog = sf.Program(n_modes)
    eng = sf.Engine("fock", backend_options={"cutoff_dim": cutoff})

    with prog.context as q:
        # Prepare Fock input state
        for i, photon_count in enumerate(input_state):
            if photon_count > 0:
                Fock(photon_count) | q[i]

        # Apply gate sequence
        idx = 0
        for gate in gate_sequence:
            if gate[0] == 'BS':
                i, j = gate[1]
                θ = params[idx]
                φ = params[idx + 1]
                BSgate(θ, φ) | (q[i], q[j])
                idx += 2
            elif gate[0] == 'PS':
                i = gate[1][0]
                θ = params[idx]
                Rgate(θ) | q[i]
                idx += 1

    # Run the program without measurement
    results = eng.run(prog)
    probs_tensor = results.state.all_fock_probs()

    # Flatten to dictionary {fock_state: prob}
    fock_states = []
    prob_values = []
    it = np.nditer(probs_tensor, flags=['multi_index'])
    for p in it:
        if p > 1e-6:  # Skip negligible
            state = it.multi_index
            if sum(state) == sum(input_state):  # Enforce same total photon number
                fock_states.append(''.join(map(str, state)))
                prob_values.append(p.item())

    # Plot
    import matplotlib.pyplot as plt
    plt.figure(figsize=(8, 5))
    plt.bar(fock_states, prob_values)
    plt.title(f"Boson Sampling Output Probabilities\nInput: {input_state}")
    plt.xlabel("Output Fock State")
    plt.ylabel("Probability")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def plot_diagram(gate_sequence,n_modes = 4):
    gate_spacing = 2
    gate_width = 1
    gate_height = 1
    n_gates = len(gate_sequence)
    fig, ax = plt.subplots(figsize=( 10, 3))
    
    # Draw the horizontal lines for modes
    for mode in range(n_modes):
        ax.hlines(y=mode, xmin=0, xmax=gate_spacing * n_gates, color='gray', linewidth=1)
    
    # Plot the gates
    for i, (gate_type, modes) in enumerate(gate_sequence):
        x = i * gate_spacing + 0.5
        if gate_type == 'PS':
            m = modes[0]
            rect = patches.Rectangle((x - gate_width / 2, m - gate_height / 2), gate_width, gate_height,
                                     linewidth=1, edgecolor='black', facecolor='lightblue')
            ax.add_patch(rect)
            ax.text(x, m, 'PS', ha='center', va='center', fontsize=8)
        elif gate_type == 'BS':
            m1, m2 = sorted(modes)
            y_center = (m1 + m2) / 2
            rect = patches.Rectangle((x - gate_width / 2, y_center - (m2 - m1 + 1) / 2), gate_width, m2 - m1 + 1,
                                     linewidth=1, edgecolor='black', facecolor='lightgreen')
            ax.add_patch(rect)
            ax.text(x, y_center, 'BS', ha='center', va='center', fontsize=8)
    
    # Formatting
    
    ax.set_yticks(range(n_modes))
    ax.set_yticklabels([f'Mode {i}' for i in range(n_modes)])
    ax.set_xticks([])
    ax.set_title("Quantum Circuit Gate Sequence Diagram", fontsize=12)
    ax.axis('off')
    
    plt.tight_layout()
    plt.show()

def get_superposition_reward(U, input_amplitudes, target_distribution, tol=1e-12):
    from collections import defaultdict

    norm = np.sqrt(sum(abs(a)**2 for a in input_amplitudes.values()))
    if norm > 0:
        input_amplitudes = {k: v / norm for k, v in input_amplitudes.items()}

    superposed_probs = defaultdict(complex)
    for fock_i, amp_i in input_amplitudes.items():
        state_i = [int(c) for c in fock_i]
        labels, amps = boson_sampling_amplitudes(U, state_i, return_results=True)
        for l, a in zip(labels, amps):
            superposed_probs[l] += amp_i * a

    prob_dist = {k: abs(v)**2 for k, v in superposed_probs.items() if abs(v)**2 > tol}

    target_states = ["".join(map(str, s)) for s, _ in target_distribution]
    target_weights = np.array([w for _, w in target_distribution], dtype=np.float64)
    target_weights /= target_weights.sum()

    actual_probs = np.array([prob_dist.get(state, 0.0) for state in target_states])
    return 1.0 - np.sum(np.abs(actual_probs - target_weights))


def plot_superposed_boson_sampling(U, input_amplitudes, tol=1e-12):
    from collections import defaultdict
    import matplotlib.pyplot as plt

    norm = np.sqrt(sum(abs(a)**2 for a in input_amplitudes.values()))
    if norm > 0:
        input_amplitudes = {k: v / norm for k, v in input_amplitudes.items()}

    superposed_probs = defaultdict(complex)
    for fock_i, amp_i in input_amplitudes.items():
        state_i = [int(c) for c in fock_i]
        labels, amps = boson_sampling_amplitudes(U, state_i, return_results=True)
        for l, a in zip(labels, amps):
            superposed_probs[l] += amp_i * a

    prob_dist = {k: abs(v)**2 for k, v in superposed_probs.items() if abs(v)**2 > tol}

    labels, probs = zip(*sorted(prob_dist.items())) if prob_dist else ([], [])
    plt.figure(figsize=(8, 5))
    plt.bar(labels, probs)
    plt.title("Boson Sampling Output Probabilities (Quantum Superposition)")
    plt.xlabel("Output Fock State")
    plt.ylabel("Probability")
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def boson_sampling_amplitudes(U, input_state, return_results=False):
    from math import factorial
    from collections import defaultdict
    n_modes = len(input_state)
    n_photons = sum(input_state)

    output_states = generate_fock_states(n_modes, n_photons)
    labels, amps = [], []

    for output_state in output_states:
        U_sub = U[np.repeat(np.arange(n_modes), output_state), :]
        U_sub = U_sub[:, np.repeat(np.arange(n_modes), input_state)]
        perm_val = perm_ryser(U_sub)
        norm = np.sqrt(np.prod([factorial(n) for n in input_state]) *
                      np.prod([factorial(n) for n in output_state]))
        amp = perm_val / norm if norm > 0 else 0
        labels.append("".join(map(str, output_state)))
        amps.append(amp)

    if return_results:
        return labels, amps
    else:
        for l, a in zip(labels, amps):
            print(f"Output {l}: amplitude = {a:.6f}")

