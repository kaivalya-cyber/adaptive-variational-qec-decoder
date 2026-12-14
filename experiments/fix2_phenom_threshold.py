"""FIX 2: Generate d=5 MWPM phenomenological data and regenerate threshold plot.

Only generates the missing d=5 MWPM data, then combines with existing d=3
data to create a proper threshold crossing figure.
"""
import gc
import json
import logging
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.classical_decoders import MWPMDecoder
from src.evaluator import _compose_paulis, _is_logical_error
from src.noise_models import DepolarizingNoise
from src.stabilizer_codes import SurfaceCode

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

RESULTS_DIR = "results/phenomenological"
FIGURES_DIR = "results/figures"


def generate_d5_phenom(p_values, n_shots=2000):
    """Generate d=5 MWPM phenomenological data matching d=3 format."""
    save_path = os.path.join(RESULTS_DIR, "threshold_phenom_5.json")
    
    if os.path.exists(save_path):
        logger.info("d=5 phenomenological data already exists, loading...")
        with open(save_path) as f:
            return json.load(f)
    
    code = SurfaceCode(5)
    decoder = MWPMDecoder(code)
    logical_ops = code.get_logical_ops()
    lx, lz = logical_ops["X"], logical_ops["Z"]
    n_rounds = 5
    
    d5_results = {
        "d": 5,
        "n_rounds": 5,
        "n_shots": n_shots,
        "p_values": p_values.tolist(),
        "p_meas_values": p_values.tolist(),
        "data": []
    }
    
    for p in p_values:
        p_meas = p  # Standard: p_meas = p
        noise = DepolarizingNoise(p)
        
        shot_results = []
        for i in range(n_shots):
            errors = noise.sample_errors(code.n_qubits, n_rounds, seed=42 + i + int(p*1000))
            syndrome_history = code.extract_syndrome_noisy(errors, p_meas, n_rounds, seed=42 + i)
            correction = decoder.decode_phenomenological(syndrome_history, p, p_meas)
            
            cumulative_error = np.zeros(code.n_qubits, dtype=int)
            for t in range(n_rounds):
                cumulative_error = _compose_paulis(cumulative_error, errors[t])
            
            residual = _compose_paulis(cumulative_error, correction)
            is_err = int(_is_logical_error(residual, lx, lz))
            shot_results.append(is_err)
        
        shot_results = np.array(shot_results)
        ler = float(np.mean(shot_results))
        
        rng = np.random.default_rng(42)
        boot_means = [float(np.mean(rng.choice(shot_results, size=n_shots, replace=True))) 
                      for _ in range(200)]
        ci_lower = float(np.percentile(boot_means, 2.5))
        ci_upper = float(np.percentile(boot_means, 97.5))
        
        d5_results["data"].append({
            "decoder": "MWPM",
            "p": float(p),
            "p_meas": float(p_meas),
            "ler": ler,
            "ci_lower": ci_lower,
            "ci_upper": ci_upper
        })
        
        logger.info("d=5 MWPM: p=%.4f, LER=%.4f [%.4f, %.4f]", p, ler, ci_lower, ci_upper)
        gc.collect()
    
    with open(save_path, "w") as f:
        json.dump(d5_results, f, indent=2)
    logger.info("Saved d=5 phenomenological data to %s", save_path)
    
    return d5_results


def regenerate_phenom_plot():
    """Regenerate phenomenological threshold figure with d=3 and d=5 curves."""
    
    # Load d=3 data
    with open(os.path.join(RESULTS_DIR, "threshold_phenom_3.json")) as f:
        d3_data = json.load(f)
    
    # Load d=5 data
    with open(os.path.join(RESULTS_DIR, "threshold_phenom_5.json")) as f:
        d5_data = json.load(f)
    
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(1, 1, figsize=(10, 7), dpi=300)
    
    # Color palette
    colors = {
        (3, "MWPM"): "#0173b2",
        (3, "Fixed_HEA_Variational"): "#de8f05",
        (5, "MWPM"): "#029e73",
    }
    styles = {
        (3, "MWPM"): ("-", "o"),
        (3, "Fixed_HEA_Variational"): ("--", "s"),
        (5, "MWPM"): ("-", "D"),
    }
    
    crossing_data = {}  # For finding crossing
    
    for d_data in [d3_data, d5_data]:
        d = d_data["d"]
        pts = d_data["data"]
        
        # Filter for p_meas == p
        pts_diag = [pt for pt in pts if abs(pt["p"] - pt["p_meas"]) < 1e-6]
        
        decoders = sorted(set(pt["decoder"] for pt in pts_diag))
        
        for dec_name in decoders:
            dec_pts = sorted(
                [pt for pt in pts_diag if pt["decoder"] == dec_name],
                key=lambda x: x["p"]
            )
            
            p_vals = [pt["p"] for pt in dec_pts]
            ler_vals = [pt["ler"] for pt in dec_pts]
            ci_lower = [pt["ci_lower"] for pt in dec_pts]
            ci_upper = [pt["ci_upper"] for pt in dec_pts]
            
            key = (d, dec_name)
            color = colors.get(key, "black")
            ls, marker = styles.get(key, ("-", "o"))
            
            label = f"{dec_name} d={d}"
            ax.plot(p_vals, ler_vals, label=label, color=color,
                    linestyle=ls, marker=marker, markersize=5, linewidth=2)
            ax.fill_between(p_vals, ci_lower, ci_upper, color=color, alpha=0.15)
            
            if dec_name == "MWPM":
                crossing_data[d] = (np.array(p_vals), np.array(ler_vals))
    
    # Find MWPM d=3 vs d=5 crossing
    if 3 in crossing_data and 5 in crossing_data:
        p3, ler3 = crossing_data[3]
        p5, ler5 = crossing_data[5]
        
        if len(p3) == len(p5):
            diff = ler3 - ler5
            for i in range(len(diff) - 1):
                if diff[i] * diff[i+1] < 0:
                    t = diff[i] / (diff[i] - diff[i+1])
                    p_cross = p3[i] + t * (p3[i+1] - p3[i])
                    ler_cross = ler3[i] + t * (ler3[i+1] - ler3[i])
                    
                    # Shaded threshold region
                    ax.axvspan(p_cross * 0.8, p_cross * 1.2,
                               alpha=0.15, color="red", label="Threshold region")
                    ax.axvline(p_cross, color="red", linestyle=":", alpha=0.7, linewidth=1.5)
                    ax.annotate(
                        f"$p_{{th}} \\approx {p_cross:.4f}$",
                        xy=(p_cross, ler_cross),
                        xytext=(p_cross * 1.5, ler_cross * 0.5),
                        fontsize=11, fontweight="bold", color="red",
                        arrowprops=dict(arrowstyle="->", color="red", lw=1.5),
                        bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.9)
                    )
                    logger.info("Threshold crossing at p=%.4f", p_cross)
                    break
            else:
                logger.info("No MWPM d=3/d=5 crossing found in measured range")
                # Add note
                ax.text(0.5, 0.02, 
                        "Note: d=3 LER < d=5 LER at all p\n"
                        "(extra noisy rounds dominate at these rates)",
                        transform=ax.transAxes, fontsize=9, style="italic",
                        verticalalignment="bottom", horizontalalignment="center",
                        bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8))
    
    # Reference line
    p_ref = np.logspace(-3, np.log10(0.06), 50)
    ax.plot(p_ref, p_ref, "--", color="gray", alpha=0.5, label="$p_L = p$")
    
    ax.set_xlabel("Physical Error Rate ($p = p_{meas}$)", fontsize=14, fontweight="bold")
    ax.set_ylabel("Logical Error Rate ($p_L$)", fontsize=14, fontweight="bold")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.0008, 0.06)
    ax.set_title("Phenomenological Threshold Crossing", fontsize=16, fontweight="bold", pad=20)
    ax.grid(True, which="both", linestyle="--", alpha=0.3)
    ax.minorticks_on()
    ax.grid(True, which="minor", linestyle=":", alpha=0.1)
    ax.legend(frameon=True, fontsize=10, loc="lower right", shadow=True)
    
    plt.tight_layout()
    save_path = os.path.join(FIGURES_DIR, "baseline_comparison.png")
    fig.savefig(save_path)
    plt.close("all")
    del fig
    gc.collect()
    logger.info("FIX 2 COMPLETE: baseline_comparison.png regenerated with d=5 curves")


def main():
    # Get p_values from existing d=3 data (diagonal points only)
    with open(os.path.join(RESULTS_DIR, "threshold_phenom_3.json")) as f:
        d3 = json.load(f)
    
    pts_diag = [pt for pt in d3["data"] 
                if pt["decoder"] == "MWPM" and abs(pt["p"] - pt["p_meas"]) < 1e-6]
    p_values = np.array(sorted(set(pt["p"] for pt in pts_diag)))
    
    logger.info("p_values for d=5 generation: %s", p_values)
    
    # Step 1: Generate d=5 MWPM data
    generate_d5_phenom(p_values, n_shots=2000)
    
    # Step 2: Regenerate plot
    regenerate_phenom_plot()


if __name__ == "__main__":
    main()
