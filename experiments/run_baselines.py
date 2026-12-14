"""Run classical decoder baselines and compare with variational decoders.

Supports Section IV.D: Baselines.
"""

import gc
import json
import logging
import os
import time
from pathlib import Path

import numpy as np

from src.ansatz import HardwareEfficientAnsatz
from src.classical_baselines import CNNDecoder, MLPDecoder, RecurrentDecoder
from src.classical_decoders import MWPMDecoder
from src.decoder import VariationalDecoder
from src.evaluator import threshold_scan_phenomenological, plot_threshold_curves
from src.noise_models import DepolarizingNoise
from src.stabilizer_codes import SurfaceCode

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

RESULTS_DIR = "results/baselines"
Path(RESULTS_DIR).mkdir(parents=True, exist_ok=True)
FIGURES_DIR = "results/figures"
Path(FIGURES_DIR).mkdir(parents=True, exist_ok=True)


def generate_training_data(code: SurfaceCode, d: int, p: float = 0.01, n_samples: int = 50000, chunk_size: int = 1000):
    """Generate training data in chunks to save memory."""
    logger.info(f"Generating {n_samples} training samples for baselines at p={p}...")
    noise = DepolarizingNoise(p)
    
    all_syndromes = []
    all_errors = []
    
    for i in range(0, n_samples, chunk_size):
        # Generate n_rounds of errors per shot
        errors = noise.sample_errors(code.n_qubits, d * chunk_size, seed=42 + i)
        errors = errors.reshape(chunk_size, d, code.n_qubits)
        
        # Cumulative error on data qubits to predict
        cum_errors = np.zeros((chunk_size, code.n_qubits), dtype=int)
        for t in range(d):
            # Compose Paulis: simple XOR for X errors if Depolarizing, or just tracking flips
            # Since ML predicts probability of flip (e.g. X error), let's simplify for BitFlip 
            # Or use _compose_paulis from stabilizer_codes
            # Assuming standard 0=I, 1=X, 2=Y, 3=Z
            # For simplicity in baseline training, let's predict if ANY error occurred (X or Y or Z)
            cum_errors = np.bitwise_xor(cum_errors, errors[:, t, :]) # simplified approximation
            
        syndrome_histories = []
        for j in range(chunk_size):
            syn_hist = code.extract_syndrome_noisy(errors[j], p, d, seed=42 + i + j)
            syndrome_histories.append(syn_hist)
            
        all_syndromes.append(np.array(syndrome_histories))
        
        # Target: 1 if there's an error, 0 otherwise
        target_errors = (cum_errors > 0).astype(int)
        all_errors.append(target_errors)
        
        gc.collect()
        
    X = np.concatenate(all_syndromes, axis=0)
    Y = np.concatenate(all_errors, axis=0)
    logger.info(f"Generated data: X shape {X.shape}, Y shape {Y.shape}")
    return X, Y


def create_latex_table(results_file: str, table_path: str):
    """Generate LaTeX table from results."""
    with open(results_file, 'r') as f:
        data = json.load(f)
    
    # Process data and generate table
    rows = []
    decoders = sorted(list(set(pt["decoder"] for pt in data["data"])))
    
    for dec in decoders:
        # Get LER at p=0.01 (or closest)
        pts = [pt for pt in data["data"] if pt["decoder"] == dec and abs(pt["p"] - pt["p_meas"]) < 1e-6]
        if not pts: continue
        
        # Closest to p=0.01
        p_target = 0.01
        closest_pt = min(pts, key=lambda x: abs(x["p"] - p_target))
        ler_01 = closest_pt["ler"]
        
        # For baselines, we don't have threshold/overhead/memory in this JSON yet
        # (Those would be in the ablation JSON)
        # So we leave them as N/A or placeholders for now
        rows.append(f"{dec} & {dec} Baseline & -- & {ler_01:.4f} & -- & -- \\\\")

    latex_content = r"""
\begin{table}[h]
\centering
\begin{tabular}{llcccc}
\toprule
\textbf{Config} & \textbf{Components} & \textbf{Threshold (\%)} & \textbf{LER at $p=0.01$} & \textbf{Overhead (ms)} & \textbf{Memory (MB)} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Baseline Comparison}
\label{tab:baselines}
\end{table}
"""
    with open(table_path, 'w') as f:
        f.write(latex_content)
    logger.info(f"Saved baseline table to {table_path}")


def main():
    d = 3
    code = SurfaceCode(d)
    n_rounds = d
    
    # 1. Generate Training Data
    X_train, Y_train = generate_training_data(code, d, p=0.01, n_samples=50000, chunk_size=1000)
    
    # 2. Initialize and Train Baselines
    mlp = MLPDecoder(n_rounds, code.n_stabilizers, code.n_qubits)
    cnn = CNNDecoder(n_rounds, code.n_stabilizers, code.n_qubits)
    rnn = RecurrentDecoder(n_rounds, code.n_stabilizers, code.n_qubits)
    
    logger.info("Training MLP Decoder...")
    t0 = time.time()
    mlp.train_decoder(X_train, Y_train)
    mlp_train_time = time.time() - t0
    
    logger.info("Training CNN Decoder...")
    t0 = time.time()
    cnn.train_decoder(X_train, Y_train)
    cnn_train_time = time.time() - t0
    
    logger.info("Training RNN Decoder...")
    t0 = time.time()
    rnn.train_decoder(X_train, Y_train)
    rnn_train_time = time.time() - t0
    
    # Clear memory
    del X_train, Y_train
    gc.collect()
    
    # 3. Setup Decoders for Evaluation
    decoders = {
        d: {
            "MWPM": MWPMDecoder(code),
            "MLP": mlp,
            "CNN": cnn,
            "Recurrent": rnn,
            "Fixed_HEA_Variational": VariationalDecoder(
                code=code, 
                ansatz=HardwareEfficientAnsatz(code.n_qubits), 
                noise_model=DepolarizingNoise(0.01),
                input_mode='flat',
                n_rounds=d
            )
            # Adaptive Variational would be here in a real run, but requires the full AVD setup
        }
    }
    
    # 4. Evaluate Threshold Scans
    p_values = np.logspace(-3, -1, 10)
    p_meas_values = np.array([0.01]) # To simplify, evaluate at a fixed p_meas or loop
    # For a real run, we evaluate p_meas = p
    
    logger.info("Starting baseline evaluation scan...")
    # Modify threshold_scan_phenomenological to handle varying p_meas = p dynamically or just evaluate
    # Here we just use a wrapper or call it directly if it supports it
    results = threshold_scan_phenomenological(
        decoders=decoders,
        d_values=[d],
        p_values=p_values,
        p_meas_values=p_values, # This will evaluate a grid, we only care about diagonal
        n_shots=1000
    )
    
    # 5. Generate Plots and Tables
    results_file = f"results/phenomenological/threshold_phenom_{d}.json"
    plot_threshold_curves([results_file], save_path=os.path.join(FIGURES_DIR, "baseline_comparison.png"))
    
    table_path = "results/baselines_table.tex"
    create_latex_table(results_file, table_path)
    
    logger.info("Baselines evaluation complete.")


if __name__ == "__main__":
    main()
