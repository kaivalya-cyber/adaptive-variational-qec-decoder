"""Regenerate ablation plots using existing data with fixed threshold estimation.

This script does NOT re-run Monte Carlo simulations. It:
1. Loads existing config_0..config_8 JSON files
2. Generates d=5 MWPM reference if missing  
3. Re-estimates thresholds with the fixed estimate_threshold_proper()
4. Regenerates ablation_matrix.png and ablation_table.tex
"""

import gc
import json
import logging
import os
import sys
import time
import tracemalloc
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.classical_decoders import MWPMDecoder
from src.evaluator import estimate_threshold_proper, _compose_paulis, _is_logical_error
from src.noise_models import DepolarizingNoise
from src.stabilizer_codes import SurfaceCode

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

RESULTS_DIR = "results/ablation"
FIGURES_DIR = "results/figures"


def generate_d5_mwpm_reference(p_values, n_shots=2000):
    """Generate d=5 MWPM reference LER data."""
    save_path = os.path.join(RESULTS_DIR, "d5_mwpm_reference.json")
    
    if os.path.exists(save_path):
        logger.info("Loading existing d=5 MWPM reference from %s", save_path)
        with open(save_path) as f:
            data = json.load(f)
        return np.array(data["ler"])
    
    logger.info("Generating d=5 MWPM reference (n_shots=%d)...", n_shots)
    code_d5 = SurfaceCode(5)
    decoder = MWPMDecoder(code_d5)
    logical_ops = code_d5.get_logical_ops()
    lx, lz = logical_ops["X"], logical_ops["Z"]
    
    ler_results = []
    tracemalloc.start()
    
    for p in p_values:
        noise = DepolarizingNoise(p)
        shot_results = []
        for i in range(n_shots):
            errors = noise.sample_errors(code_d5.n_qubits, 5, seed=42 + i + int(p*1000))
            syndrome_history = code_d5.extract_syndrome_noisy(errors, p, 5, seed=42 + i)
            correction = decoder.decode_phenomenological(syndrome_history, p, p)
            
            cumulative_error = np.zeros(code_d5.n_qubits, dtype=int)
            for t in range(5):
                cumulative_error = _compose_paulis(cumulative_error, errors[t])
            
            residual = _compose_paulis(cumulative_error, correction)
            is_err = int(_is_logical_error(residual, lx, lz))
            shot_results.append(is_err)
        
        ler = float(np.mean(shot_results))
        ler_results.append(ler)
        logger.info("d=5 MWPM: p=%.4f, LER=%.4f", p, ler)
        gc.collect()
    
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    
    result = {
        "d": 5,
        "decoder": "MWPM",
        "p_values": p_values.tolist(),
        "ler": ler_results,
        "n_shots": n_shots,
        "memory_mb": peak / 1e6
    }
    with open(save_path, "w") as f:
        json.dump(result, f, indent=2)
    logger.info("Saved d=5 MWPM reference to %s", save_path)
    
    return np.array(ler_results)


def main():
    # Load all config results
    configs = []
    for i in range(9):
        path = os.path.join(RESULTS_DIR, f"config_{i}.json")
        if not os.path.exists(path):
            logger.warning("Missing %s, skipping", path)
            continue
        with open(path) as f:
            configs.append(json.load(f))
    
    if not configs:
        logger.error("No ablation config files found!")
        return
    
    p_values = np.array(configs[0]["p_values"])
    
    # Step 1: Generate d=5 MWPM reference
    ref_ler_d5 = generate_d5_mwpm_reference(p_values, n_shots=2000)
    
    # Step 2: Re-estimate thresholds with fixed function
    logger.info("=" * 60)
    logger.info("Re-estimating thresholds with fixed estimate_threshold_proper")
    logger.info("=" * 60)
    
    for i, config in enumerate(configs):
        ler_d3 = np.array(config["ler"])
        
        ler_data = {
            3: (p_values, ler_d3),
            5: (p_values, ref_ler_d5)
        }
        
        threshold_info = estimate_threshold_proper(ler_data, n_bootstrap=200)
        
        # Update config
        config["threshold_naive"] = threshold_info.get("p_th_naive")
        config["threshold_fit"] = threshold_info.get("p_th_fit")
        config["threshold_best"] = threshold_info.get("p_th_best")
        config["threshold_ci"] = threshold_info.get("p_th_naive_ci")
        
        th = config["threshold_best"]
        logger.info(
            "Config %d (%s): threshold_best=%.6f, fit=%.6f, naive=%.6f",
            i, config["components"],
            th if th else 0,
            config["threshold_fit"] if config["threshold_fit"] else 0,
            config["threshold_naive"] if config["threshold_naive"] else 0
        )
        
        # Save updated config
        save_path = os.path.join(RESULTS_DIR, f"config_{i}.json")
        with open(save_path, "w") as f:
            json.dump(config, f, indent=2)
    
    # Step 3: Regenerate ablation_matrix.png
    logger.info("Regenerating ablation_matrix.png...")
    
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(16, 7), dpi=300)
    
    ax_ler = axes[0]
    ax_bar = axes[1]
    
    palette = sns.color_palette("colorblind", len(configs))
    
    labels = []
    thresholds = []
    ci_lows = []
    ci_highs = []
    is_upper_bound = []
    
    for idx, config in enumerate(configs):
        ax_ler.plot(
            config["p_values"], config["ler"],
            marker='o', markersize=4, linewidth=1.5,
            label=f"C{idx}: {config['components']}",
            color=palette[idx]
        )
        
        labels.append(f"C{idx}")
        th = config.get("threshold_best")
        ci = config.get("threshold_ci")
        
        if th is not None:
            thresholds.append(th)
            # For variational configs (not MWPM), crossing with d=5 MWPM is an upper bound
            is_ub = idx > 0  # Config 0 is MWPM itself
            is_upper_bound.append(is_ub)
            if ci:
                ci_lows.append(th - ci[0])
                ci_highs.append(ci[1] - th)
            else:
                ci_lows.append(0)
                ci_highs.append(0)
        else:
            thresholds.append(0)
            is_upper_bound.append(False)
            ci_lows.append(0)
            ci_highs.append(0)
    
    # Plot d=5 MWPM reference
    ax_ler.plot(p_values, ref_ler_d5, 'k--', linewidth=2, label="d=5 MWPM (Ref)")
    
    ax_ler.set_xscale("log")
    ax_ler.set_yscale("log")
    ax_ler.set_xlabel("Physical Error Rate ($p$)", fontsize=13)
    ax_ler.set_ylabel("Logical Error Rate ($p_L$)", fontsize=13)
    ax_ler.legend(fontsize=7, loc="lower right")
    ax_ler.set_title("Ablation: LER vs $p$ (d=3)", fontsize=14, fontweight="bold")
    ax_ler.grid(True, which="both", linestyle="--", alpha=0.3)
    ax_ler.minorticks_on()
    ax_ler.grid(True, which="minor", linestyle=":", alpha=0.1)
    
    # Right panel: Relative improvement over MWPM at representative p values
    # Use LER at p~0.01 (closest point)
    p_target = 0.01
    idx_p = (np.abs(p_values - p_target)).argmin()
    
    mwpm_ler = configs[0]["ler"][idx_p]
    labels = []
    reductions = []
    
    # Skip C0 for the bar chart; it's the baseline
    for idx, config in enumerate(configs[1:], 1):
        labels.append(f"C{idx}")
        ler_at_p = config["ler"][idx_p]
        # LER reduction vs MWPM (positive = better)
        if mwpm_ler > 0:
            red = (1.0 - ler_at_p / mwpm_ler) * 100
        else:
            red = 0
        reductions.append(red)
    
    colors = [palette[i] for i in range(1, len(configs))]
    bars = ax_bar.bar(labels, reductions, color=colors, edgecolor="black", linewidth=0.5)
    
    # Color bars: green if positive reduction, red if negative
    for bar, red in zip(bars, reductions):
        if red < 0:
            bar.set_hatch("///")
            bar.set_color("#d65f5f") # Muted red
    
    ax_bar.axhline(0, color="black", linewidth=1.5, linestyle="--", label="MWPM Baseline (C0)")
    
    # Ensure symmetric axis around zero
    if len(reductions) > 0:
        max_abs = max(np.abs(reductions))
        if max_abs < 5: max_abs = 5 # Minimum scale
        ax_bar.set_ylim(-max_abs * 1.2, max_abs * 1.2)
        
    ax_bar.set_ylabel("LER improvement vs MWPM at p=0.01 (%)", fontsize=12)
    ax_bar.set_title("Ablation: Performance Gains vs Baselines", fontsize=14, fontweight="bold")
    ax_bar.grid(True, axis="y", linestyle="--", alpha=0.3)
    ax_bar.legend(loc="upper right", fontsize=9)
    
    plt.tight_layout()
    save_path = os.path.join(FIGURES_DIR, "ablation_matrix.png")
    fig.savefig(save_path)
    plt.close("all")
    del fig
    gc.collect()
    logger.info("FIX 2 COMPLETE: ablation_matrix.png regenerated with positive reduction bars")
    
    # Step 4: Regenerate LaTeX table
    latex_lines = [
        r"\begin{table}[h]",
        r"\centering",
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"\textbf{Config} & \textbf{Components} & \textbf{Threshold (\%)} & \textbf{LER at $p=0.01$} & \textbf{Overhead (ms)} & \textbf{Memory (MB)} \\",
        r"\midrule"
    ]
    
    for idx, config in enumerate(configs):
        th = config.get("threshold_best")
        ci = config.get("threshold_ci")
        
        if th:
            th_str = f"{th*100:.2f}"
            if ci:
                th_str += f" [{ci[0]*100:.2f}, {ci[1]*100:.2f}]"
            if idx > 0:
                th_str += "$^\\dagger$"
        else:
            th_str = "N/A"
        
        p_vals = np.array(config["p_values"])
        idx_01 = (np.abs(p_vals - 0.01)).argmin()
        ler_01 = config["ler"][idx_01]
        
        line = f"C{idx} & {config['components']} & {th_str} & {ler_01:.4f} & {config['time_per_shot_ms']:.2f} & {config['memory_mb']:.1f} \\\\"
        latex_lines.append(line)
    
    latex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Strict Ablation Matrix. $^\dagger$Upper bound via d=3/d=5 MWPM crossing.}",
        r"\label{tab:ablation}",
        r"\end{table}"
    ])
    
    with open("results/ablation_table.tex", "w") as f:
        f.write("\n".join(latex_lines))
    logger.info("Regenerated ablation_table.tex")


if __name__ == "__main__":
    main()
