"""Evaluation utilities for QEC decoders.

Provides threshold scanning, decoder comparison, plotting, and
wall-clock overhead benchmarking.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from .noise_models import NoiseModel, create_noise_model
from .stabilizer_codes import StabilizerCode

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

FIGURES_DIR: str = "results/figures"
DEFAULT_N_SHOTS: int = 1000
PLOT_STYLE: str = "seaborn-v0_8-whitegrid"

# Ensure output directory exists
Path(FIGURES_DIR).mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Threshold scan
# ---------------------------------------------------------------------------

def threshold_scan(
    decoder: Any,
    code: StabilizerCode,
    noise_model_factory: Callable[[float], NoiseModel],
    p_values: np.ndarray,
    n_shots_per_p: int = DEFAULT_N_SHOTS,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Scan logical error rate vs. physical error rate.

    Parameters
    ----------
    decoder : object
        A decoder with a ``decode(syndrome)`` method.
    code : StabilizerCode
        The QEC code.
    noise_model_factory : callable
        Function ``p -> NoiseModel`` for varying the error rate.
    p_values : np.ndarray
        Array of physical error rates to scan.
    n_shots_per_p : int
        Number of Monte Carlo shots per error rate.
    seed : int
        Base random seed.

    Returns
    -------
    dict
        ``{'p_values': array, 'logical_error_rates': array}``.
    """
    logical_error_rates = np.zeros(len(p_values))
    logical_ops = code.get_logical_ops()
    lx, lz = logical_ops["X"], logical_ops["Z"]

    for idx, p in enumerate(p_values):
        noise = noise_model_factory(p)
        errors = noise.sample_errors(code.n_qubits, n_shots_per_p, seed=seed + idx)
        n_logical_errors = 0

        for i in range(n_shots_per_p):
            syndrome = code.extract_syndrome(errors[i])
            correction = decoder.decode(syndrome)
            residual = _compose_paulis(errors[i], correction)
            if _is_logical_error(residual, lx, lz):
                n_logical_errors += 1

        logical_error_rates[idx] = n_logical_errors / n_shots_per_p
        logger.info(
            "p=%.4f: logical error rate = %.6f (%d/%d)",
            p,
            logical_error_rates[idx],
            n_logical_errors,
            n_shots_per_p,
        )

    return {"p_values": p_values, "logical_error_rates": logical_error_rates}


# ---------------------------------------------------------------------------
# Decoder comparison
# ---------------------------------------------------------------------------

def compare_decoders(
    decoders_dict: Dict[str, Any],
    code: StabilizerCode,
    noise_model_factory: Callable[[float], NoiseModel],
    p_values: np.ndarray,
    n_shots: int = DEFAULT_N_SHOTS,
    seed: int = 42,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Benchmark multiple decoders across noise levels.

    Parameters
    ----------
    decoders_dict : dict
        ``{name: decoder}`` mapping.
    code : StabilizerCode
        The QEC code.
    noise_model_factory : callable
        ``p -> NoiseModel``.
    p_values : np.ndarray
        Physical error rates.
    n_shots : int
        Shots per error rate per decoder.
    seed : int
        Base random seed.

    Returns
    -------
    dict
        ``{decoder_name: {'p_values': array, 'logical_error_rates': array}}``.
    """
    results = {}
    for name, decoder in decoders_dict.items():
        logger.info("Evaluating decoder: %s", name)
        results[name] = threshold_scan(
            decoder, code, noise_model_factory, p_values, n_shots, seed
        )
    return results


# ---------------------------------------------------------------------------
# Phenomenological Threshold scan
# ---------------------------------------------------------------------------

def threshold_scan_phenomenological(
    decoders: Dict[int, Dict[str, Any]],
    d_values: List[int],
    p_values: np.ndarray,
    p_meas_values: np.ndarray,
    n_shots: int = 1000,
    n_bootstrap: int = 500,
    seed: int = 42,
) -> Dict[int, Any]:
    """Scan logical error rate vs physical error rate under phenomenological noise.

    Parameters
    ----------
    decoders : Dict[int, Dict[str, Any]]
        A dictionary mapping distance `d` to a dictionary of decoders.
    d_values : List[int]
        Distances to evaluate.
    p_values : np.ndarray
        Data error rates.
    p_meas_values : np.ndarray
        Measurement error rates.
    n_shots : int
        Number of Monte Carlo shots.
    n_bootstrap : int
        Number of bootstrap resamples for confidence intervals.
    seed : int
        Random seed.
    """
    import gc
    import json
    from .noise_models import DepolarizingNoise
    # Both _compose_paulis and _is_logical_error are defined in this module
    
    Path("results/phenomenological").mkdir(parents=True, exist_ok=True)
    all_results = {}
    
    for d in d_values:
        save_path = f"results/phenomenological/threshold_phenom_{d}.json"
        d_results = {
            "d": d,
            "n_rounds": d,
            "n_shots": n_shots,
            "p_values": p_values.tolist(),
            "p_meas_values": p_meas_values.tolist(),
            "data": []
        }
        
        decoder_dict = decoders[d]
        for name, decoder in decoder_dict.items():
            # Assumes decoder has a `.code` attribute. If it's a MWPMDecoder, it does.
            code = getattr(decoder, 'code', None)
            if code is None:
                continue
                
            logical_ops = code.get_logical_ops()
            lx, lz = logical_ops["X"], logical_ops["Z"]
            is_mwpm = hasattr(decoder, "decode_phenomenological")
            
            for p_meas in p_meas_values:
                for idx, p in enumerate(p_values):
                    noise = DepolarizingNoise(p)
                    
                    shot_results = []
                    for i in range(n_shots):
                        errors = noise.sample_errors(code.n_qubits, d, seed=seed + i + int(p*1000) + int(p_meas*1000))
                        syndrome_history = code.extract_syndrome_noisy(errors, p_meas, d, seed=seed + i)
                        
                        if is_mwpm:
                            correction = decoder.decode_phenomenological(syndrome_history, p, p_meas)
                        else:
                            correction = decoder.decode(syndrome_history)
                            
                        cumulative_error = np.zeros(code.n_qubits, dtype=int)
                        for t in range(d):
                            cumulative_error = _compose_paulis(cumulative_error, errors[t])
                            
                        residual = _compose_paulis(cumulative_error, correction)
                        is_err = int(_is_logical_error(residual, lx, lz))
                        shot_results.append(is_err)
                        
                        if (i + 1) % 10 == 0:
                            temp_ler = np.mean(shot_results)
                            logger.info(f"d={d}, {name}: p={p:.4f}, p_meas={p_meas:.4f}, shot {i+1}/{n_shots}: LER={temp_ler:.4f}")
                            
                    shot_results = np.array(shot_results)
                    ler = float(np.mean(shot_results))
                    
                    rng = np.random.default_rng(seed)
                    boot_means = [np.mean(rng.choice(shot_results, size=n_shots, replace=True)) for _ in range(n_bootstrap)]
                    ci_lower = float(np.percentile(boot_means, 2.5))
                    ci_upper = float(np.percentile(boot_means, 97.5))
                    
                    data_point = {
                        "decoder": name,
                        "p": float(p),
                        "p_meas": float(p_meas),
                        "ler": ler,
                        "ci_lower": ci_lower,
                        "ci_upper": ci_upper
                    }
                    d_results["data"].append(data_point)
                    
                    with open(save_path, "w") as f:
                        json.dump(d_results, f, indent=2)
                        
                    gc.collect()
        
        all_results[d] = d_results
    
    return all_results


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_threshold_curve(
    results: Dict[str, Dict[str, np.ndarray]],
    title: str = "Logical Error Rate Comparison",
    save_path: Optional[str] = None,
    show: bool = False,
    thresholds: Optional[List[float]] = None,
) -> plt.Figure:
    """Plot threshold curves for multiple decoders with professional styling.

    Parameters
    ----------
    results : dict
        Output of ``compare_decoders``.
    title : str
        Plot title.
    save_path : str, optional
        Path to save the figure.
    show : bool
        Whether to display the plot.
    thresholds : list of float, optional
        List of threshold values to plot as vertical lines.

    Returns
    -------
    matplotlib.figure.Figure
    """
    sns.set_theme(style="whitegrid")
    plt.rcParams.update({'font.size': 12})
    
    fig, ax = plt.subplots(1, 1, figsize=(10, 7))

    # Colorblind safe palette
    # Blue: Adaptive, Orange: HEA, Black: MWPM, Purple: Lookup
    color_map = {
        "Adaptive": "#0173b2",
        "Variational": "#de8f05",
        "MWPM": "black",
        "LookupTable": "#cc78bc",
        "p_L = p": "gray"
    }
    
    def get_color(name):
        for k, v in color_map.items():
            if k in name: return v
        return None

    # Sort results to have baselines first for better layering
    sorted_names = sorted(results.keys(), key=lambda x: ("MWPM" in x, "Lookup" in x), reverse=True)
    
    active_curves = {}
    
    for name in sorted_names:
        data = results[name]
        p_vals = np.array(data["p_values"])
        ler_vals = np.array(data["logical_error_rates"])
        
        # Filter out zero LER values before plotting on log scale
        valid_idx = ler_vals > 0
        p_plot = p_vals[valid_idx]
        ler_plot = ler_vals[valid_idx]

        if len(p_plot) == 0:
            continue

        color = get_color(name)
        ls = "--" if "Lookup" in name else "-"
        m = "o" if "Adaptive" in name else "s" if "Variational" in name else "D"
        lw = 2.5 if "Adaptive" in name or "Variational" in name else 1.5
        z = 10 if "Adaptive" in name else 5

        line, = ax.semilogy(
            p_plot,
            ler_plot,
            label=name,
            color=color,
            linestyle=ls,
            marker=m,
            linewidth=lw,
            markersize=7,
            zorder=z,
            alpha=0.9
        )
        active_curves[name] = (p_plot, ler_plot, color)

    # Shaded region between Adaptive and HEA if both exist for same distance
    adaptive_keys = [k for k in results.keys() if "Adaptive" in k]
    hea_keys = [k for k in results.keys() if "Variational" in k]
    
    for a_key in adaptive_keys:
        # Extract distance string (e.g., 'd3') from key
        d_str = a_key.split("_")[-1]
        for h_key in hea_keys:
            if d_str in h_key and a_key in active_curves and h_key in active_curves:
                p_a, ler_a, _ = active_curves[a_key]
                p_h, ler_h, _ = active_curves[h_key]
                # Assuming p_values are aligned
                ax.fill_between(p_a, ler_a, ler_h, color=color_map["Adaptive"], alpha=0.1, zorder=1)

    # Reference line: p_logical = p_physical
    p_ref = list(results.values())[0]["p_values"]
    ax.semilogy(p_ref, p_ref, "--", color=color_map["p_L = p"], alpha=0.6, label="$p_L = p$", zorder=0)

    # Add vertical lines for thresholds if provided
    if thresholds:
        for th in thresholds:
            if 0 < th <= 0.11:
                ax.axvline(x=th, color="red", linestyle=":", alpha=0.5, linewidth=1.5)
                ax.text(th + 0.002, ax.get_ylim()[1]*0.7, f"$p_{{th}}={th}$", 
                        rotation=90, color="red", alpha=0.7, fontsize=11, fontweight="bold")

    ax.set_xlabel("Physical Error Rate (p)", fontsize=14, fontweight="bold")
    ax.set_ylabel("Logical Error Rate ($p_L$)", fontsize=14, fontweight="bold")
    ax.set_title(title, fontsize=16, fontweight="bold", pad=20)
    
    ax.set_xlim(0, 0.11)
    ax.grid(True, which="both", linestyle="--", alpha=0.3)
    ax.grid(True, which="minor", linestyle=":", alpha=0.1)
    
    ax.legend(frameon=True, fontsize=10, loc="lower right", shadow=True)

    plt.tight_layout()

    if save_path is None:
        save_path = os.path.join(FIGURES_DIR, "combined_thresholds.png")
    fig.savefig(save_path, dpi=300)
    logger.info("Saved enhanced threshold plot to %s", save_path)

    if show:
        plt.show()

    return fig


def plot_threshold_curves(
    results_files: List[str], 
    save_path: Optional[str] = None
) -> None:
    """Plot phenomenological threshold curves with 95% confidence bands."""
    import json
    import gc
    sns.set_theme(style="whitegrid")
    
    fig, ax = plt.subplots(1, 1, figsize=(10, 7))
    
    # Custom color palette for distances
    color_map = {3: "#0173b2", 5: "#de8f05", 7: "#029e73"}
    
    for file_path in results_files:
        with open(file_path, "r") as f:
            data = json.load(f)
        
        d = data["d"]
        pts = data["data"]
        
        # Plot for p_meas == p (standard assumption)
        pts_filtered = [pt for pt in pts if abs(pt["p"] - pt["p_meas"]) < 1e-6]
        
        if not pts_filtered:
            continue
            
        # Group by decoder
        decoders = set([pt["decoder"] for pt in pts_filtered])
        
        for decoder_name in decoders:
            dec_pts = [pt for pt in pts_filtered if pt["decoder"] == decoder_name]
            dec_pts.sort(key=lambda x: x["p"])
            
            p_vals = [pt["p"] for pt in dec_pts]
            ler_vals = [pt["ler"] for pt in dec_pts]
            ci_lower = [pt["ci_lower"] for pt in dec_pts]
            ci_upper = [pt["ci_upper"] for pt in dec_pts]
            
            color = color_map.get(d, "black")
            ls = "--" if "Variational" in decoder_name else "-"
            marker = "s" if "Variational" in decoder_name else "o"
            
            ax.plot(p_vals, ler_vals, label=f"{decoder_name} d={d}", color=color, linestyle=ls, marker=marker)
            ax.fill_between(p_vals, ci_lower, ci_upper, color=color, alpha=0.2)
            
    # Reference line
    if p_vals:
        ax.plot(p_vals, p_vals, "--", color="gray", alpha=0.6, label="$p_L = p$")

    ax.set_xlabel("Physical Error Rate (p = $p_{meas}$)", fontsize=14, fontweight="bold")
    ax.set_ylabel("Logical Error Rate ($p_L$)", fontsize=14, fontweight="bold")
    ax.set_yscale("log")
    ax.set_title("Phenomenological Threshold Crossing", fontsize=16, fontweight="bold", pad=20)
    ax.grid(True, which="both", linestyle="--", alpha=0.3)
    ax.legend(frameon=True, fontsize=10, loc="lower right", shadow=True)
    
    if save_path is None:
        save_path = os.path.join(FIGURES_DIR, "phenom_threshold.png")
    fig.savefig(save_path, dpi=300)
    logger.info("Saved phenomenological threshold plot to %s", save_path)
    
    plt.close('all')
    del fig
    gc.collect()




def plot_threshold_curves(
    results_files: List[str], 
    save_path: Optional[str] = None
) -> None:
    """Plot phenomenological threshold curves with 95% confidence bands."""
    import json
    import gc
    sns.set_theme(style="whitegrid")
    
    fig, ax = plt.subplots(1, 1, figsize=(10, 7))
    
    # Custom color palette for distances
    color_map = {3: "#0173b2", 5: "#de8f05", 7: "#029e73"}
    
    for file_path in results_files:
        with open(file_path, "r") as f:
            data = json.load(f)
        
        d = data["d"]
        pts = data["data"]
        
        # Plot for p_meas == p (standard assumption)
        pts_filtered = [pt for pt in pts if abs(pt["p"] - pt["p_meas"]) < 1e-6]
        
        if not pts_filtered:
            continue
            
        # Group by decoder
        decoders = set([pt["decoder"] for pt in pts_filtered])
        
        for decoder_name in decoders:
            dec_pts = [pt for pt in pts_filtered if pt["decoder"] == decoder_name]
            dec_pts.sort(key=lambda x: x["p"])
            
            p_vals = [pt["p"] for pt in dec_pts]
            ler_vals = [pt["ler"] for pt in dec_pts]
            ci_lower = [pt["ci_lower"] for pt in dec_pts]
            ci_upper = [pt["ci_upper"] for pt in dec_pts]
            
            color = color_map.get(d, "black")
            ls = "--" if "Variational" in decoder_name else "-"
            marker = "s" if "Variational" in decoder_name else "o"
            
            ax.plot(p_vals, ler_vals, label=f"{decoder_name} d={d}", color=color, linestyle=ls, marker=marker)
            ax.fill_between(p_vals, ci_lower, ci_upper, color=color, alpha=0.2)
            
    # Reference line
    if p_vals:
        ax.plot(p_vals, p_vals, "--", color="gray", alpha=0.6, label="$p_L = p$")

    ax.set_xlabel("Physical Error Rate (p = $p_{meas}$)", fontsize=14, fontweight="bold")
    ax.set_ylabel("Logical Error Rate ($p_L$)", fontsize=14, fontweight="bold")
    ax.set_yscale("log")
    ax.set_title("Phenomenological Threshold Crossing", fontsize=16, fontweight="bold", pad=20)
    ax.grid(True, which="both", linestyle="--", alpha=0.3)
    ax.legend(frameon=True, fontsize=10, loc="lower right", shadow=True)
    
    if save_path is None:
        save_path = os.path.join(FIGURES_DIR, "phenom_threshold.png")
    fig.savefig(save_path, dpi=300)
    logger.info("Saved phenomenological threshold plot to %s", save_path)
    
    plt.close('all')
    del fig
    gc.collect()


def estimate_threshold_proper(
    ler_data: Dict[int, Tuple[np.ndarray, np.ndarray]], 
    n_bootstrap: int = 2000, 
    seed: int = 42
) -> Dict[str, Any]:
    """Estimate threshold using scaling ansatz log(LER) = a + b * log(p/p_th) * d^nu.
    
    Falls back to naive crossing estimate (linear interpolation where
    LER_d3 and LER_d5 cross) if the fit fails or returns a boundary value.
    
    Parameters
    ----------
    ler_data : dict
        Mapping from distance d to a tuple (p_values, ler_values).
    n_bootstrap : int
        Number of bootstrap samples for confidence intervals.
    seed : int
        Random seed for bootstrap.
    
    Returns
    -------
    dict
        Threshold estimates and fits.
    """
    from scipy.optimize import curve_fit
    import numpy as np

    def ansatz(X, p_th, a, b, nu):
        p, d = X
        p = np.maximum(p, 1e-10)
        return a + b * np.log(p / p_th) * (d ** nu)

    # Prepare data
    p_all = []
    d_all = []
    log_ler_all = []
    
    for d, (p_vals, ler_vals) in ler_data.items():
        for p, ler in zip(p_vals, ler_vals):
            if ler > 0:
                p_all.append(p)
                d_all.append(d)
                log_ler_all.append(np.log(ler))
                
    p_all = np.array(p_all)
    d_all = np.array(d_all)
    log_ler_all = np.array(log_ler_all)
    
    if len(p_all) < 4:
        return {"error": "Not enough non-zero LER data points to fit ansatz",
                "p_th_fit": None, "p_th_naive": None,
                "fit_params": None, "fit_residuals": None}

    # Compute p range for bounds and initial guess
    p_min = float(np.min(p_all))
    p_max = float(np.max(p_all))
    p_median = float(np.median(p_all))

    # Initial guess: p_th at median of p range, not near the boundary
    p0 = [p_median, np.log(0.1), 1.0, 0.5]
    # Bounds: p_th strictly within (p_min, p_max), nu in (0.1, 3.0)
    bounds = ([p_min, -np.inf, -np.inf, 0.1], [p_max, np.inf, np.inf, 3.0])
    
    p_th_fit = None
    popt = None
    residuals = None
    
    try:
        popt, pcov = curve_fit(
            ansatz, (p_all, d_all), log_ler_all,
            p0=p0, bounds=bounds, maxfev=10000
        )
        p_th_fit = popt[0]
        residuals = log_ler_all - ansatz((p_all, d_all), *popt)
        
        # Validate: if p_th is at or near the sweep boundary, the fit failed
        if p_th_fit <= p_min * 1.01 or p_th_fit >= p_max * 0.99:
            logger.warning(
                "THRESHOLD FIT FAILED — returned value %.6f is at sweep boundary "
                "[%.6f, %.6f], using crossing estimate instead",
                p_th_fit, p_min, p_max
            )
            p_th_fit = None
            
    except Exception as e:
        logger.error("Curve fit failed with error: %s", str(e))

    # --- Naive crossing estimate (robust fallback) ---
    # Find where LER curves for the two distances cross
    naive_p_th = None
    naive_p_th_ci = None
    d_keys = sorted(ler_data.keys())
    
    if len(d_keys) >= 2:
        d_small, d_large = d_keys[0], d_keys[-1]
        p_s, ler_s = ler_data[d_small]
        p_l, ler_l = ler_data[d_large]
        
        p_s = np.array(p_s, dtype=float)
        p_l = np.array(p_l, dtype=float)
        ler_s = np.array(ler_s, dtype=float)
        ler_l = np.array(ler_l, dtype=float)
        
        # Method 1: Direct linear interpolation crossing
        # Find where diff = ler_s - ler_l changes sign
        # (Below threshold: d_large has lower LER so diff > 0;
        #  Above threshold: d_large has higher LER so diff < 0)
        if len(p_s) == len(p_l) and np.allclose(p_s, p_l):
            # Same p grid — direct comparison
            valid = (ler_s > 0) & (ler_l > 0)
            if np.sum(valid) >= 2:
                p_v = p_s[valid]
                diff = ler_s[valid] - ler_l[valid]
                
                # Look for sign change
                for i in range(len(diff) - 1):
                    if diff[i] * diff[i+1] < 0:
                        # Linear interpolation between p_v[i] and p_v[i+1]
                        t = diff[i] / (diff[i] - diff[i+1])
                        naive_p_th = float(p_v[i] + t * (p_v[i+1] - p_v[i]))
                        logger.info(
                            "Naive crossing found at p_th=%.6f "
                            "(between p=%.6f and p=%.6f)",
                            naive_p_th, p_v[i], p_v[i+1]
                        )
                        break
                
                if naive_p_th is None:
                    # No crossing found — check if diff is always positive or negative
                    if np.all(diff > 0):
                        logger.info(
                            "No crossing: d=%d always has higher LER than d=%d "
                            "(threshold above sweep range)",
                            d_small, d_large
                        )
                    elif np.all(diff < 0):
                        logger.info(
                            "No crossing: d=%d always has lower LER than d=%d "
                            "(threshold below sweep range)",
                            d_small, d_large
                        )
        else:
            # Different p grids — use interpolation
            from scipy.interpolate import interp1d
            try:
                valid_s = ler_s > 0
                valid_l = ler_l > 0
                if np.sum(valid_s) >= 2 and np.sum(valid_l) >= 2:
                    f_s = interp1d(np.log(p_s[valid_s]), np.log(ler_s[valid_s]),
                                   bounds_error=False, fill_value="extrapolate")
                    f_l = interp1d(np.log(p_l[valid_l]), np.log(ler_l[valid_l]),
                                   bounds_error=False, fill_value="extrapolate")
                    
                    log_p_range = np.linspace(
                        max(np.log(p_s[valid_s].min()), np.log(p_l[valid_l].min())),
                        min(np.log(p_s[valid_s].max()), np.log(p_l[valid_l].max())),
                        200
                    )
                    diff = f_s(log_p_range) - f_l(log_p_range)
                    for i in range(len(diff) - 1):
                        if diff[i] * diff[i+1] < 0:
                            t = diff[i] / (diff[i] - diff[i+1])
                            naive_p_th = float(np.exp(
                                log_p_range[i] + t * (log_p_range[i+1] - log_p_range[i])
                            ))
                            break
            except Exception as e:
                logger.warning("Interpolated crossing failed: %s", str(e))

    # Bootstrap CI for naive threshold (if found)
    if naive_p_th is not None and len(d_keys) >= 2:
        rng = np.random.default_rng(seed)
        boot_thresholds = []
        for _ in range(min(n_bootstrap, 200)):
            boot_data = {}
            for d_key in [d_small, d_large]:
                p_v, ler_v = ler_data[d_key]
                # Resample with replacement (treat LER as binomial proportion)
                n_eff = 2000  # assumed shot count
                boot_ler = rng.binomial(n_eff, np.clip(ler_v, 0, 1)) / n_eff
                boot_data[d_key] = (np.array(p_v), boot_ler)
            
            p_bs, ler_bs = boot_data[d_small]
            p_bl, ler_bl = boot_data[d_large]
            diff_b = ler_bs - ler_bl
            for i in range(len(diff_b) - 1):
                if diff_b[i] * diff_b[i+1] < 0:
                    t = diff_b[i] / (diff_b[i] - diff_b[i+1])
                    boot_thresholds.append(float(p_bs[i] + t * (p_bs[i+1] - p_bs[i])))
                    break
        
        if boot_thresholds:
            naive_p_th_ci = (
                float(np.percentile(boot_thresholds, 2.5)),
                float(np.percentile(boot_thresholds, 97.5))
            )
            logger.info(
                "Bootstrap CI for threshold: [%.6f, %.6f] (n=%d samples)",
                naive_p_th_ci[0], naive_p_th_ci[1], len(boot_thresholds)
            )

    # Use naive crossing as primary if fit failed
    best_p_th = p_th_fit if p_th_fit is not None else naive_p_th
    
    return {
        "p_th_fit": p_th_fit,
        "p_th_naive": naive_p_th,
        "p_th_naive_ci": naive_p_th_ci,
        "p_th_best": best_p_th,
        "fit_params": popt.tolist() if popt is not None else None,
        "fit_residuals": residuals.tolist() if residuals is not None else None
    }


def plot_threshold_methodology(
    ler_data: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]], 
    fit_results: Dict[str, Any],
    save_path: Optional[str] = None
) -> None:
    """Generate the threshold methodology justification plot."""
    import matplotlib.pyplot as plt
    import seaborn as sns
    import gc
    
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    color_map = {3: "#0173b2", 5: "#de8f05", 7: "#029e73"}
    
    # Panel 1: Raw curves + Threshold
    ax1 = axes[0]
    for d, (p_vals, ler_vals, ci_low, ci_high) in ler_data.items():
        c = color_map.get(d, "black")
        ax1.plot(p_vals, ler_vals, marker='o', label=f"d={d}", color=c)
        ax1.fill_between(p_vals, ci_low, ci_high, color=c, alpha=0.2)
        
    p_th = fit_results.get("p_th_fit")
    if p_th is not None:
        ax1.axvline(p_th, color="red", linestyle="--", label=f"Fitted $p_{{th}}$={p_th:.4f}")
        
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("Physical Error Rate ($p$)")
    ax1.set_ylabel("Logical Error Rate ($p_L$)")
    ax1.legend()
    ax1.set_title("Raw LER Curves")
    
    # Panel 2: Scaling Collapse
    ax2 = axes[1]
    if p_th is not None and fit_results.get("fit_params") is not None:
        popt = fit_results["fit_params"]
        nu = popt[3]
        for d, (p_vals, ler_vals, _, _) in ler_data.items():
            valid = ler_vals > 0
            p = p_vals[valid]
            ler = ler_vals[valid]
            
            x_collapse = (p - p_th) * (d ** (1/nu))
            c = color_map.get(d, "black")
            ax2.plot(x_collapse, ler, marker='o', label=f"d={d}", color=c)
            
        ax2.set_yscale("log")
        ax2.set_xlabel("Rescaled Error Rate $(p - p_{th}) d^{1/\\nu}$")
        ax2.set_ylabel("Logical Error Rate ($p_L$)")
        ax2.legend()
        ax2.set_title("Finite-size Scaling Collapse")
        
    plt.tight_layout()
    if save_path is None:
        save_path = os.path.join(FIGURES_DIR, "threshold_methodology.png")
    fig.savefig(save_path, dpi=300)
    plt.close('all')
    del fig
    gc.collect()


def plot_training_history(
    history: Dict[str, List[float]],
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot training metrics.

    Parameters
    ----------
    history : dict
        Training history dictionary with keys 'losses',
        'logical_error_rates', 'gradient_norms'.
    save_path : str, optional
        Output path.

    Returns
    -------
    matplotlib.figure.Figure
    """
    sns.set_theme(style="whitegrid")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    epochs = range(1, len(history["losses"]) + 1)

    # Loss
    axes[0].plot(epochs, history["losses"], linewidth=2, color="tab:blue")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training Loss")

    # Logical error rate
    axes[1].semilogy(
        epochs, history["logical_error_rates"], linewidth=2, color="tab:red"
    )
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Logical Error Rate")
    axes[1].set_title("Logical Error Rate")

    # Gradient norms
    axes[2].plot(epochs, history["gradient_norms"], linewidth=2, color="tab:green")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("||∇||")
    axes[2].set_title("Gradient Norm")

    plt.tight_layout()

    if save_path is None:
        save_path = os.path.join(FIGURES_DIR, "training_history.png")
    fig.savefig(save_path, dpi=150)
    logger.info("Saved training history plot to %s", save_path)

    return fig


# ---------------------------------------------------------------------------
# Decoder overhead
# ---------------------------------------------------------------------------

def compute_decoder_overhead(
    decoder: Any,
    code: StabilizerCode,
    noise_model: NoiseModel,
    n_shots: int = 100,
    seed: int = 42,
) -> Dict[str, float]:
    """Measure wall-clock decoding time per shot.

    Parameters
    ----------
    decoder : object
        Decoder with a ``decode`` method.
    code : StabilizerCode
        The QEC code.
    noise_model : NoiseModel
        Noise model for generating test syndromes.
    n_shots : int
        Number of decoding calls to average over.
    seed : int
        Random seed.

    Returns
    -------
    dict
        ``{'mean_time_ms': float, 'std_time_ms': float,
          'total_time_s': float, 'n_shots': int}``.
    """
    errors = noise_model.sample_errors(code.n_qubits, n_shots, seed=seed)

    times: List[float] = []
    for i in range(n_shots):
        syndrome = code.extract_syndrome(errors[i])
        t0 = time.perf_counter()
        _ = decoder.decode(syndrome)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000.0)  # ms

    result = {
        "mean_time_ms": float(np.mean(times)),
        "std_time_ms": float(np.std(times)),
        "total_time_s": float(np.sum(times) / 1000.0),
        "n_shots": n_shots,
    }
    logger.info(
        "Decoder overhead: %.3f ± %.3f ms per decode (%d shots)",
        result["mean_time_ms"],
        result["std_time_ms"],
        n_shots,
    )
    return result


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def _compose_paulis(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compose two Pauli vectors.

    Parameters
    ----------
    a, b : np.ndarray

    Returns
    -------
    np.ndarray
    """
    ax = np.isin(a, [1, 2]).astype(int)
    az = np.isin(a, [2, 3]).astype(int)
    bx = np.isin(b, [1, 2]).astype(int)
    bz = np.isin(b, [2, 3]).astype(int)

    rx = (ax + bx) % 2
    rz = (az + bz) % 2

    result = np.zeros_like(a)
    result[(rx == 1) & (rz == 0)] = 1
    result[(rx == 1) & (rz == 1)] = 2
    result[(rx == 0) & (rz == 1)] = 3
    return result


def _is_logical_error(residual: np.ndarray, lx: np.ndarray, lz: np.ndarray) -> bool:
    """Check if residual corresponds to a non-trivial logical error.
    
    A residual error is logical if it anticommutes with the logical operators.
    In the symplectic basis, commutation is (x1*z2 + z1*x2) % 2.
    """
    res_x = np.isin(residual, [1, 2]).astype(int)
    res_z = np.isin(residual, [2, 3]).astype(int)
    log_x = np.isin(lx, [1, 2]).astype(int)
    log_z = np.isin(lz, [2, 3]).astype(int)

    # Check if residual anticommutes with logical Z (signifies X-type logical error)
    # Check if residual anticommutes with logical X (signifies Z-type logical error)
    comm_x = np.sum(res_x * log_z + res_z * np.isin(lz, [1, 2]).astype(int)) % 2
    comm_z = np.sum(res_x * np.isin(lx, [2, 3]).astype(int) + res_z * log_x) % 2
    
    return bool(comm_x or comm_z)


# ---------------------------------------------------------------------------
# Extended comparison (includes continuous selector and online learner)
# ---------------------------------------------------------------------------

def compare_all_decoders(
    decoders_dict: Dict[str, Any],
    code: StabilizerCode,
    noise_model_factory: Callable[[float], NoiseModel],
    p_values: np.ndarray,
    n_shots: int = DEFAULT_N_SHOTS,
    seed: int = 42,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Benchmark all decoders including continuous and online variants.

    This extends ``compare_decoders`` to include continuous selector and
    online learner results alongside existing decoders.

    Parameters
    ----------
    decoders_dict : dict
        ``{name: decoder}`` mapping. Decoders must have a ``decode(syndrome)``
        method.  Continuous selectors should have ``decode_continuous`` and
        online learners should have a ``decoder`` attribute.
    code : StabilizerCode
        The QEC code.
    noise_model_factory : callable
        ``p -> NoiseModel``.
    p_values : np.ndarray
        Physical error rates to scan.
    n_shots : int
        Shots per error rate.
    seed : int
        Base random seed.

    Returns
    -------
    dict
        ``{decoder_name: {'p_values': array, 'logical_error_rates': array}}``.
    """
    results = {}
    for name, decoder in decoders_dict.items():
        logger.info("Evaluating decoder: %s", name)
        results[name] = threshold_scan(
            decoder, code, noise_model_factory, p_values, n_shots, seed
        )
    return results


def plot_combined_figure(
    results: Dict[str, Dict[str, np.ndarray]],
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Generate final combined paper figure with all decoder variants.

    Shows standard decoders, continuous selector, and online learner
    on the same threshold plot for direct comparison.

    Parameters
    ----------
    results : dict
        Output of ``compare_all_decoders``.
    save_path : str, optional
        Output path.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import gc

    if save_path is None:
        save_path = os.path.join(FIGURES_DIR, "combined_all_decoders.png")

    fig = plot_threshold_curve(
        results,
        title="All Decoders: Logical Error Rate Comparison",
        save_path=save_path,
    )

    plt.close("all")
    del fig
    gc.collect()

    logger.info("Saved combined all-decoders figure to %s", save_path)
    return None
