import numpy as np
import pandas as pd
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use('Agg')  # Headless backend for local script execution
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
        return matches[0]  # Fix: return first match if list
    raise FileNotFoundError(f"Could not locate '{filename}' in {BASE_DIR}")

def load_subject_ids(file_path):
    with open(file_path, "r") as f:
        content = f.read()
    import re
    return sorted(list(set(re.findall(r"sub-\d+", content))))

# ==============================================================================
# CONFIGURATION
# ==============================================================================
TRIM_SEGMENTS = 25     # Set to 0 for full data, or 20 to strip initial prompt spike
N_PERMUTATIONS = 1000
TARGET_LAYERS = [1, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28]
RNG_SEED = 426
rng = np.random.default_rng(RNG_SEED)
# ==============================================================================

# 1. Load Segment Timestamps
csv_path = find_path("word_annotations_exact_timing.csv")
df_annot = pd.read_csv(csv_path)

unique_segs = df_annot.drop_duplicates(subset=["segment_onset_seconds"]).sort_values("segment_onset_seconds").reset_index(drop=True)

TR_DUR = 1.5
TOTAL_TRS = 475
OFF = -15

seg_bounds = []
for idx, row in unique_segs.iterrows(): 
    onset = row["segment_onset_seconds"] + OFF
    offset = (unique_segs.loc[idx + 1, "segment_onset_seconds"] + OFF if idx < len(unique_segs) - 1 else onset + 4.0 + OFF)
    start_tr = min(max(0, int(np.floor(onset / TR_DUR))), TOTAL_TRS - 1)
    end_tr = min(max(start_tr + 1, int(np.ceil(offset / TR_DUR))), TOTAL_TRS)
    seg_bounds.append((start_tr, end_tr))

# Apply Trimming if enabled
if TRIM_SEGMENTS > 0:
    print(f"TRIMMING MODE ACTIVE: Stripping initial {TRIM_SEGMENTS} segments (Segments #{TRIM_SEGMENTS+1} to #{len(seg_bounds)} remaining)...")
    seg_bounds = seg_bounds[TRIM_SEGMENTS:]
else:
    print(f"FULL DATA MODE: Analyzing all {len(seg_bounds)} narrative segments...")

N_SEGMENTS = len(seg_bounds)

# 2. Setup Subjects and Networks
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

results_seg = []

# 3. Process Segment RSA
for lyr in TARGET_LAYERS:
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
        
        rho_obs, p_param = spearmanr(d_model_seg, d_brain_seg)
        
        ranks_brain = rankdata(d_brain_seg)
        r_brain_std = (ranks_brain - np.mean(ranks_brain)) / np.std(ranks_brain)
        rho_null = np.mean(r_surr_std * r_brain_std[None, :], axis=1)
        
        p_empirical = (1.0 + np.sum(np.abs(rho_null) >= np.abs(rho_obs))) / (N_PERMUTATIONS + 1.0)
        
        results_seg.append({
            "Layer": lyr,
            "Network": net,
            "spearman_rho": rho_obs,
            "p_parametric": p_param,
            "p_empirical": p_empirical
        })

df_res = pd.DataFrame(results_seg)
rej, p_fdr, _, _ = multipletests(df_res["p_empirical"], alpha=0.05, method="fdr_bh")
df_res["p_fdr"] = p_fdr
df_res["sig_fdr"] = rej

prefix = f"stripped_{TRIM_SEGMENTS}segs_" if TRIM_SEGMENTS > 0 else "full_"
out_csv = BASE_DIR / f"data/{prefix}rsa_segment_aggregation_results_trimmed_delayed.csv"
if not out_csv.parent.exists():
    out_csv = BASE_DIR / f"{prefix}rsa_segment_aggregation_results_trimmed_delayed.csv"
df_res.to_csv(out_csv, index=False)
print(f"\nSaved results to {out_csv}")
print(f"FDR Significant count (q < 0.05): {rej.sum()} / {len(df_res)}")
print(df_res[df_res["sig_fdr"]])

# 4. Local Integrated Plot Generation
print("\nGenerating local heatmap visualization...")
pivot_rho = df_res.pivot(index="Network", columns="Layer", values="spearman_rho")
pivot_fdr = df_res.pivot(index="Network", columns="Layer", values="p_fdr")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(35, 20))

sns.heatmap(pivot_rho, annot=True, fmt="+.3f", cmap="vlag", center=0, ax=ax1, cbar_kws={"label": "Spearman rho"})
title_suffix = f"(Stripped Segments 1-{TRIM_SEGMENTS})" if TRIM_SEGMENTS > 0 else "(Full Story)"
ax1.set_title(f"Segment RSA Alignment {title_suffix}", fontsize=11, fontweight="bold")
ax1.set_xlabel("Transformer Layer")

sns.heatmap(pivot_fdr, annot=True, fmt=".3f", cmap="Blues_r", vmin=0, vmax=0.05, ax=ax2, cbar_kws={"label": "FDR q-value"})
ax2.set_title(f"FDR Corrected q-values {title_suffix}\n(Phase-Permutation Null)", fontsize=11, fontweight="bold")
ax2.set_xlabel("Transformer Layer")

plt.tight_layout()

plot_out = BASE_DIR / f"data/{prefix}rsa_segment_plot_trimmed_delayed.png"
if not plot_out.parent.exists():
    plot_out = BASE_DIR / f"{prefix}rsa_segment_plot_trimmed_delayed.png"

plt.savefig(plot_out, dpi=200, bbox_inches="tight")
plt.close()
print(f"Saved local plot to {plot_out}")
