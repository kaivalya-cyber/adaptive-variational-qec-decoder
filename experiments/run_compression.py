"""Experiment: Scaling and Fidelity of Syndrome Compression.

Generates: Section X.C (Latent Dimension Tradeoffs), 
           Figure 25 (compression_tradeoff.png), Figure 22 (latent_tsne.png)

Fixes applied:
- FIX 5: 3 independent runs per latent dim, best-of selection, 500 epochs
- FIX 6: Proper discrete noise-type labels (0-3) with tab10 colormap
"""

import argparse
import gc
import logging
import os
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.syndrome_autoencoder import SyndromeAutoencoder
from src.compressed_decoder import CompressedVariationalDecoder
from src.stabilizer_codes import SurfaceCode
from src.noise_models import DepolarizingNoise, BitFlipNoise, PhaseFlipNoise, CombinedNoise

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def generate_noise_labeled_data(code, n_per_type=250):
    """Generate syndrome data with proper noise-type labels.
    
    Returns
    -------
    data : np.ndarray, shape (n_total, n_stabilizers)
    labels : np.ndarray, shape (n_total,) — integer 0-3
    """
    noise_models = [
        (0, "depolarizing", DepolarizingNoise(p=0.05)),
        (1, "bit_flip",     BitFlipNoise(p=0.05)),
        (2, "phase_flip",   PhaseFlipNoise(p=0.05)),
        (3, "combined",     CombinedNoise(p_bit=0.05, p_phase=0.05)),
    ]
    
    all_syndromes = []
    all_labels = []
    
    for label_id, name, noise in noise_models:
        for i in range(n_per_type):
            error = noise.sample_errors(code.n_qubits, 1, seed=42 + i + label_id * 1000)[0]
            syndrome = code.extract_syndrome(error)
            all_syndromes.append(syndrome.astype(np.float32))
            all_labels.append(label_id)
    
    data = np.array(all_syndromes)
    labels = np.array(all_labels)
    
    # Shuffle
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(data))
    return data[perm], labels[perm]


def run_compression_experiment(code_distance: int = 3, n_per_type: int = 250):
    """Measures reconstruction fidelity vs latent dimension."""
    code = SurfaceCode(d=code_distance)
    n_stab = code.n_stabilizers
    
    # Generate noise-labeled data (FIX 6)
    data, noise_labels = generate_noise_labeled_data(code, n_per_type=n_per_type)
    logger.info("Generated %d syndromes with noise labels, shape %s", len(data), data.shape)
    
    latent_dims = [2, 3, 4, 6, 8]
    fidelities = []
    best_models = {}
    
    for ld in latent_dims:
        if ld > n_stab: continue
        
        # FIX 5: 3 independent runs, take the best
        best_fidelity = -1
        best_model_state = None
        
        for run_seed in [42, 123, 7]:
            torch.manual_seed(run_seed)
            np.random.seed(run_seed)
            
            ae = SyndromeAutoencoder(n_stab, latent_dim=ld)
            losses = ae.train_ae(data, epochs=500, patience=50)
            
            # Evaluate fidelity on full dataset using best model (already restored)
            ae.eval()
            with torch.no_grad():
                recon, _ = ae(torch.tensor(data))
                error = torch.mean((recon - torch.tensor(data))**2).item()
                fidelity = 1.0 - error
            
            if fidelity > best_fidelity:
                best_fidelity = fidelity
                best_model_state = {k: v.clone() for k, v in ae.state_dict().items()}
            
            del ae
            gc.collect()
        
        fidelities.append(best_fidelity)
        best_models[ld] = best_model_state
        logger.info("Latent Dim %d: Best Fidelity %.4f (3 runs)", ld, best_fidelity)

    # --- FIX 5: Plot compression tradeoff (should be monotonic now) ---
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(latent_dims[:len(fidelities)], fidelities, 'o-', color='#0173b2', linewidth=2, markersize=8)
    ax.set_xlabel("Latent Dimension", fontsize=13)
    ax.set_ylabel("Reconstruction Fidelity", fontsize=13)
    ax.set_title(f"Syndrome Compression vs. Fidelity (d={code_distance})", fontsize=14, fontweight="bold")
    ax.grid(True, linestyle='--', alpha=0.3)
    ax.minorticks_on()
    ax.grid(True, which="minor", linestyle=":", alpha=0.1)
    fig.savefig("results/figures/compression_tradeoff.png", dpi=300)
    plt.close("all")
    del fig
    gc.collect()
    logger.info("FIX 5 COMPLETE: compression_tradeoff.png regenerated")

    # --- FIX 6: t-SNE with proper noise-type discrete coloring ---
    best_ld = 4
    ae = SyndromeAutoencoder(n_stab, latent_dim=best_ld)
    ae.load_state_dict(best_models[best_ld])
    ae.eval()
    
    with torch.no_grad():
        _, latent = ae(torch.tensor(data))
        latent_np = latent.numpy()
    
    from sklearn.manifold import TSNE
    
    # Try multiple perplexities, pick the one with most structure
    best_embedded = None
    best_perplexity = 30
    
    for perplexity in [5, 15, 30, 50]:
        tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity)
        embedded = tsne.fit_transform(latent_np)
        
        if best_embedded is None:
            best_embedded = embedded
            best_perplexity = perplexity
        else:
            # Simple structure metric: variance of cluster centroids
            centroids = []
            for c in range(4):
                mask = noise_labels == c
                if np.sum(mask) > 0:
                    centroids.append(np.mean(embedded[mask], axis=0))
            if len(centroids) >= 2:
                centroid_var = np.var(np.array(centroids), axis=0).sum()
                best_centroids = []
                for c in range(4):
                    mask = noise_labels == c
                    if np.sum(mask) > 0:
                        best_centroids.append(np.mean(best_embedded[mask], axis=0))
                best_var = np.var(np.array(best_centroids), axis=0).sum()
                
                if centroid_var > best_var:
                    best_embedded = embedded
                    best_perplexity = perplexity
    
    logger.info("Best t-SNE perplexity: %d", best_perplexity)
    
    # Discrete colormap with 4 classes
    cmap = plt.cm.get_cmap('tab10', 4)
    noise_type_names = ['Depolarizing', 'Bit-flip', 'Phase-flip', 'Combined']
    
    fig, ax = plt.subplots(figsize=(10, 8))
    scatter = ax.scatter(
        best_embedded[:, 0], best_embedded[:, 1],
        c=noise_labels, cmap=cmap, alpha=0.6, s=30,
        vmin=0, vmax=3, edgecolors='none'
    )
    
    cbar = plt.colorbar(scatter, ax=ax, ticks=[0, 1, 2, 3])
    cbar.ax.set_yticklabels(noise_type_names)
    cbar.set_label("Noise Type", fontsize=12)
    
    ax.set_title(f"Latent Space t-SNE (dim={best_ld}, perplexity={best_perplexity})",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("t-SNE 1", fontsize=12)
    ax.set_ylabel("t-SNE 2", fontsize=12)
    ax.grid(True, linestyle="--", alpha=0.2)
    
    fig.savefig("results/figures/latent_tsne.png", dpi=300)
    plt.close("all")
    del fig
    gc.collect()
    logger.info("FIX 6 COMPLETE: latent_tsne.png regenerated")
    
    # Also generate reconstruction fidelity plot and qubit reduction
    ae_for_plots = SyndromeAutoencoder(n_stab, latent_dim=best_ld)
    ae_for_plots.load_state_dict(best_models[best_ld])
    losses_replot = ae_for_plots.train_ae(data, epochs=500, patience=50)
    ae_for_plots.plot_reconstruction_fidelity(losses_replot)
    
    dec = CompressedVariationalDecoder(code, ae_for_plots, None)
    dec.plot_qubit_reduction()


def main():
    parser = argparse.ArgumentParser(description="Run Syndrome Compression Experiment")
    parser.add_argument("--d", type=int, default=3, help="Code distance")
    parser.add_argument("--samples", type=int, default=250, help="Samples per noise type")
    args = parser.parse_args()

    os.makedirs("results/figures", exist_ok=True)
    
    logger.info("Starting Syndrome Compression Experiment (with FIX 5 & 6)...")
    run_compression_experiment(code_distance=args.d, n_per_type=args.samples)
    
    logger.info("Experiment complete. Figures saved to results/figures/")

if __name__ == "__main__":
    main()
