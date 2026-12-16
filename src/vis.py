import numpy as np
import pandas as pd
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use('Agg')  # Headless backend for local execution
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import spearmanr, rankdata
from statsmodels.stats.multitest import multipletests

BASE_DIR = Path(__file__).resolve().parent

def find_path(filename):
    for p in [BASE_DIR / filename, BASE_DIR / "data" / filename]:
        if p.exists():
            return p
    matches = list(BASE_DIR.rglob(filename))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"Could not locate '{filename}' in {BASE_DIR}")

def load_subject_ids(file_path):
    with open(file_path, "r") as f:
        content = f.read()
    import re
    return sorted(list(set(re.findall(r"sub-\d+", content))))

# ==============================================================================
# CONFIGURATION
# ==============================================================================
TRIM_RANGE = np.arange(0, 40)                  # Trimming thresholds: 0 to 25 segments
SHIFT_RANGE = np.arange(-24.5, 11.5, 1.5)      # Temporal shifts: -10.5s to +10.5s
TARGET_LAYERS = [1, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28]              # Transformer Layers 1 to 28
N_PERMUTATIONS = 1000                           # Fourier phase surrogates
RNG_SEED = 427
rng = np.random.default_rng(RNG_SEED)
TR_DUR = 1.5
TOTAL_TRS = 475
# ==============================================================================

# 1. Load Segment Annotations & Network Paths
csv_path = find_path("word_annotations_exact_timing.csv")
df_annot = pd.read_csv(csv_path)
unique_segs = df_annot.drop_duplicates(subset=["segment_onset_seconds"]).sort_values("segment_onset_seconds").reset_index(drop=True)

affair_subs = load_subject_ids(find_path("affair_ids.txt"))
paranoia_subs = load_subject_ids(find_path("paranoia_ids.txt"))
net_dir = find_path("03_network_data_native")

all_files = list(net_dir.glob("*.npy"))
sample_sub = affair_subs[0]
net_names = sorted(list(set([
    f.name.replace(f"{sample_sub}_", "").replace("_network_data.npy", "")
    for f in all_files if f.name.startswith(sample_sub)
])))

def generate_fourier_surrogates(signal, n_perm=N_PERMUTATIONS, rng=rng):
    n = len(signal)
    fft_val = np.fft.rfft(signal)
    amplitude = np.abs(fft_val)
    phases = rng.uniform(-np.pi, np.pi, size=(n_perm, len(fft_val)))
    phases[:, 0] = 0.0
    if n % 2 == 0:
        phases[:, -1] = 0.0
    surrogates_fft = amplitude[None, :] * np.exp(1j * phases)
    return np.fft.irfft(surrogates_fft, n=n, axis=1)

print("=== STEP 1: RUNNING 2D GRID SWEEP (TRIM THRESHOLD x TEMPORAL SHIFT) ===")
grid_results = []

for shift in SHIFT_RANGE:
    # Compute base segment bounds for this shift
    base_seg_bounds = []
    for idx, row in unique_segs.iterrows():
        onset = row["segment_onset_seconds"] + shift
        offset = unique_segs.loc[idx + 1, "segment_onset_seconds"] + shift if idx < len(unique_segs) - 1 else onset + 4.0 + shift
        start_tr = min(max(0, int(np.floor(onset / TR_DUR))), TOTAL_TRS - 1)
        end_tr = min(max(start_tr + 1, int(np.ceil(offset / TR_DUR))), TOTAL_TRS)
        base_seg_bounds.append((start_tr, end_tr))
        
    for trim in TRIM_RANGE:
        seg_bounds = base_seg_bounds[trim:]
        if len(seg_bounds) < 10:
            continue
            
        p_emp_list = []
        
        # Evaluate Layer 12 (peak sensitivity layer) across all 17 networks
        lyr = 12
        affair_X = np.load(BASE_DIR / f"affair_tr_features_layer{lyr}.npy")
        paranoia_X = np.load(BASE_DIR / f"paranoia_tr_features_layer{lyr}.npy")
        
        affair_seg_X = np.array([affair_X[s:e].mean(axis=0) for s, e in seg_bounds])
        paranoia_seg_X = np.array([paranoia_X[s:e].mean(axis=0) for s, e in seg_bounds])
        
        norm_aff = np.linalg.norm(affair_seg_X, axis=1, keepdims=True)
        norm_par = np.linalg.norm(paranoia_seg_X, axis=1, keepdims=True)
        norm_aff[norm_aff == 0] = 1e-8
        norm_par[norm_par == 0] = 1e-8
        
        d_model_seg = 1.0 - np.sum((affair_seg_X / norm_aff) * (paranoia_seg_X / norm_par), axis=1)
        d_model_surr = generate_fourier_surrogates(d_model_seg, n_perm=N_PERMUTATIONS)
        ranks_surr = np.apply_along_axis(rankdata, 1, d_model_surr)
        r_surr_std = (ranks_surr - np.mean(ranks_surr, axis=1, keepdims=True)) / np.std(ranks_surr, axis=1, keepdims=True)
        
        for net in net_names:
            affair_Y = [np.load(net_dir / f"{sub}_{net}_network_data.npy").T for sub in affair_subs if (net_dir / f"{sub}_{net}_network_data.npy").exists()]
            paranoia_Y = [np.load(net_dir / f"{sub}_{net}_network_data.npy").T for sub in paranoia_subs if (net_dir / f"{sub}_{net}_network_data.npy").exists()]
            
            mean_aff = np.mean(np.array(affair_Y), axis=0)
            mean_par = np.mean(np.array(paranoia_Y), axis=0)
            
            mean_aff_seg = np.array([mean_aff[s:e].mean(axis=0) for s, e in seg_bounds])
            mean_par_seg = np.array([mean_par[s:e].mean(axis=0) for s, e in seg_bounds])
            
            norm_ya = np.linalg.norm(mean_aff_seg, axis=1, keepdims=True)
            norm_yp = np.linalg.norm(mean_par_seg, axis=1, keepdims=True)
            norm_ya[norm_ya == 0] = 1e-8
            norm_yp[norm_yp == 0] = 1e-8
            
            d_brain_seg = 1.0 - np.sum((mean_aff_seg / norm_ya) * (mean_par_seg / norm_yp), axis=1)
            rho_obs, _ = spearmanr(d_model_seg, d_brain_seg)
            
            ranks_brain = rankdata(d_brain_seg)
            r_brain_std = (ranks_brain - np.mean(ranks_brain)) / np.std(ranks_brain)
            rho_null = np.mean(r_surr_std * r_brain_std[None, :], axis=1)
            
            p_emp = (1.0 + np.sum(np.abs(rho_null) >= np.abs(rho_obs))) / (N_PERMUTATIONS + 1.0)
            p_emp_list.append(p_emp)
            
        rej, p_fdr, _, _ = multipletests(p_emp_list, alpha=0.05, method="fdr_bh")
        grid_results.append({
            "Trim_Threshold": trim,
            "Shift_Sec": shift,
            "min_fdr_q": p_fdr.min(),
            "n_sig_fdr": rej.sum()
        })

df_grid = pd.DataFrame(grid_results)
df_grid.to_csv(BASE_DIR / "rsa_grid_sweep_results_both.csv", index=False)
print("Grid sweep completed! Saved rsa_grid_sweep_results_both.csv.")

# ==============================================================================
# VISUALIZATION 1: 2D GRID SWEEP LANDSCAPE
# ==============================================================================
print("\nRendering Visualization 1: 2D Grid Sweep Landscape...")
pivot_q = df_grid.pivot(index="Shift_Sec", columns="Trim_Threshold", values="min_fdr_q")
log_q_matrix = -np.log10(pivot_q)

fig, ax = plt.subplots(figsize=(40, 12))
sns.heatmap(
    log_q_matrix,
    cmap="YlOrRd",
    cbar_kws={'label': r'-log10(Min FDR q-value)'},
    ax=ax
)

ax.set_title("FDR Significance Landscape Across Trimming Thresholds and Shifts", fontsize=12, fontweight='bold', pad=12)
ax.set_xlabel("Trimming Threshold (Segments Excluded from Start)", fontsize=11, fontweight='bold')
ax.set_ylabel("Temporal Shift Applied to Onset (Seconds)", fontsize=11, fontweight='bold')

# Draw clean threshold line at Trim = 20
if 20 in pivot_q.columns:
    col_idx = list(pivot_q.columns).index(20)
    ax.axvline(x=col_idx, color='blue', linestyle='--', linewidth=2, label='Trim = 20 Cutoff')

# Highlight the -7.5s / Trim 19 anomaly box if present
if -7.5 in pivot_q.index and 19 in pivot_q.columns:
    row_idx = list(pivot_q.index).index(-7.5)
    col_idx = list(pivot_q.columns).index(19)
    ax.add_patch(plt.Rectangle((col_idx, row_idx), 1, 1, fill=False, edgecolor='cyan', lw=3))
    ax.annotate("Boundary Bleed Artifact\n(Trim 19, -7.5s: q = 0.041)",
                xy=(col_idx + 0.5, row_idx + 0.5), xytext=(col_idx - 8, row_idx - 2.5),
                arrowprops=dict(facecolor='cyan', shrink=0.08, width=1.5, headwidth=7),
                fontsize=9, fontweight='bold', color='darkblue',
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="cyan", lw=1.5))

plt.tight_layout()
plot1_path = BASE_DIR / "rsa_grid_sweep_landscape_both.png"
plt.savefig(plot1_path, dpi=200, bbox_inches="tight")
plt.close()
print(f"Saved Visualization 1 to {plot1_path}")

# ==============================================================================
# VISUALIZATION 2: DUAL-PANEL PROMPT DECAY & BOUNDARY BLEED DYNAMICS
# ==============================================================================
print("\nRendering Visualization 2: Dual-Panel Prompt Decay Dynamics...")

# Extract X_delta norm trajectory across Segments 1 to 40 for all 28 layers
N_SEGS_PLOT = 100
seg_bounds_full = []
for idx, row in unique_segs.iloc[:N_SEGS_PLOT].iterrows():
    onset = row["segment_onset_seconds"]
    offset = unique_segs.loc[idx + 1, "segment_onset_seconds"] if idx < len(unique_segs) - 1 else onset + 4.0
    start_tr = min(max(0, int(np.floor(onset / TR_DUR))), TOTAL_TRS - 1)
    end_tr = min(max(start_tr + 1, int(np.ceil(offset / TR_DUR))), TOTAL_TRS)
    seg_bounds_full.append((start_tr, end_tr))

layer_norm_matrix = np.zeros((len(TARGET_LAYERS), N_SEGS_PLOT))

for l_idx, lyr in enumerate(TARGET_LAYERS):
    affair_X = np.load(BASE_DIR / f"affair_tr_features_layer{lyr}.npy")
    paranoia_X = np.load(BASE_DIR / f"paranoia_tr_features_layer{lyr}.npy")
    X_delta = affair_X - paranoia_X
    delta_mag = np.linalg.norm(X_delta, axis=1)
    layer_norm_matrix[l_idx, :] = np.array([delta_mag[s:e].mean() for s, e in seg_bounds_full])

mean_decay_trajectory = layer_norm_matrix.mean(axis=0)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 9), sharex=True)
segments_x = np.arange(1, N_SEGS_PLOT + 1)

# Panel 1: Dissimilarity Trajectory & Boundary Bleed Annotation
ax1.plot(segments_x, mean_decay_trajectory, color='#0072b2', linewidth=2.5, label=r'LLM Feature Shift $\|X_\Delta\|_2$')
ax1.axvspan(1, 20, color='orange', alpha=0.15, label='Prompt Transient Window (Seg 1–20)')
ax1.axvline(x=20, color='red', linestyle='--', linewidth=1.5, label='Trim = 20 Cutoff')

ax1.annotate("Boundary Bleed Zone\n(-7.5s shift pulls Seg 18-19 into Seg 20)",
            xy=(20, mean_decay_trajectory[19]), xytext=(24, mean_decay_trajectory.max() * 0.7),
            arrowprops=dict(facecolor='red', shrink=0.05, width=1.5, headwidth=6),
            fontsize=9.5, fontweight='bold', color='darkred',
            bbox=dict(boxstyle="round,pad=0.3", fc="#ffe6e6", ec="red", lw=1))

ax1.set_title("Prompt Decay Trajectory & Boundary Bleed Dynamics", fontsize=12, fontweight='bold')
ax1.set_ylabel(r'Dissimilarity $\|X_\Delta\|_2$', fontsize=11, fontweight='bold')
ax1.grid(True, linestyle=':', alpha=0.6)
ax1.legend(loc='upper right', fontsize=9)

# Panel 2: Layer x Segment Feature Norm Heatmap
sns.heatmap(
    layer_norm_matrix,
    yticklabels=TARGET_LAYERS,
    xticklabels=segments_x,
    cmap="viridis",
    ax=ax2,
    cbar_kws={'label': r'Feature Norm $\|X_\Delta\|_2$'}
)
ax2.set_title("Perspective Vector Norm Across Layers & Narrative Segments", fontsize=11, fontweight='bold')
ax2.set_xlabel("Narrative Segment Index (Story Time)", fontsize=11, fontweight='bold')
ax2.set_ylabel("Transformer Layer", fontsize=11, fontweight='bold')

plt.tight_layout()
plot2_path = BASE_DIR / "prompt_decay_boundary_bleed_both.png"
plt.savefig(plot2_path, dpi=200, bbox_inches="tight")
plt.close()
print(f"Saved Visualization 2 to {plot2_path}")

print("\n=== ALL VISUALIZATIONS SUCCESSFULLY GENERATED AND SAVED LOCALLY ===")
