import numpy as np
import pandas as pd
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use('Agg')  # Headless backend prevents Qt GUI crash
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr
from scipy.signal import butter, filtfilt

BASE_DIR = Path(__file__).resolve().parent

def find_path(filename):
    for p in [BASE_DIR / filename, BASE_DIR / "data" / filename]:
        if p.exists():
            return p
    matches = list(BASE_DIR.rglob(filename))
    if matches:
        return matches
    raise FileNotFoundError(f"Could not locate '{filename}' in {BASE_DIR}")

def load_subject_ids(file_path):
    with open(file_path, "r") as f:
        content = f.read()
    import re
    return sorted(list(set(re.findall(r"sub-\d+", content))))

affair_subs = load_subject_ids(find_path("affair_ids.txt"))
paranoia_subs = load_subject_ids(find_path("paranoia_ids.txt"))
net_dir = find_path("03_network_data_native")

all_files = list(net_dir.glob("*.npy"))
sample_sub = affair_subs[0]
net_names = sorted(list(set([
    f.name.replace(f"{sample_sub}_", "").replace("_network_data.npy", "")
    for f in all_files if f.name.startswith(sample_sub)
])))

TARGET_LAYERS = [6, 10, 12, 14, 16, 18, 24]
# Wider lag scan: -20 to +20 TRs (-30s to +30s relative to +4.5s baseline)
LAGS = list(range(0, 10))
b, a = butter(N=2, Wn=0.01, btype='highpass', fs=1/1.5)

results_wide_lag = []

for lyr in TARGET_LAYERS:
    print(f"Running Wide RSA Lag Scan (-20 to +20 TRs) for Layer {lyr:02d}...")
    
    affair_X = np.load(BASE_DIR / f"affair_tr_features_layer{lyr}.npy")
    paranoia_X = np.load(BASE_DIR / f"paranoia_tr_features_layer{lyr}.npy")
    
    norm_aff = np.linalg.norm(affair_X, axis=1, keepdims=True)
    norm_par = np.linalg.norm(paranoia_X, axis=1, keepdims=True)
    norm_aff[norm_aff == 0] = 1e-8
    norm_par[norm_par == 0] = 1e-8
    
    cos_sim_llm = np.sum((affair_X / norm_aff) * (paranoia_X / norm_par), axis=1)
    d_model_base = 1.0 - cos_sim_llm
    d_model_base = filtfilt(b, a, d_model_base)
    
    for net in net_names:
        affair_Y_list = [np.load(net_dir / f"{sub}_{net}_network_data.npy").T for sub in affair_subs if (net_dir / f"{sub}_{net}_network_data.npy").exists()]
        paranoia_Y_list = [np.load(net_dir / f"{sub}_{net}_network_data.npy").T for sub in paranoia_subs if (net_dir / f"{sub}_{net}_network_data.npy").exists()]
        
        if not affair_Y_list or not paranoia_Y_list:
            continue
            
        mean_Y_affair = np.mean(np.array(affair_Y_list), axis=0)
        mean_Y_paranoia = np.mean(np.array(paranoia_Y_list), axis=0)
        
        norm_ya = np.linalg.norm(mean_Y_affair, axis=1, keepdims=True)
        norm_yp = np.linalg.norm(mean_Y_paranoia, axis=1, keepdims=True)
        norm_ya[norm_ya == 0] = 1e-8
        norm_yp[norm_yp == 0] = 1e-8
        
        cos_sim_brain = np.sum((mean_Y_affair / norm_ya) * (mean_Y_paranoia / norm_yp), axis=1)
        d_brain = 1.0 - cos_sim_brain
        d_brain = filtfilt(b, a, d_brain)
        
        for lag in LAGS:
            if lag == 0:
                d_model_shifted = d_model_base.copy()
            elif lag > 0:
                d_model_shifted = np.zeros_like(d_model_base)
                d_model_shifted[lag:] = d_model_base[:-lag]
                d_model_shifted[:lag] = d_model_base[0]
            else:
                d_model_shifted = np.zeros_like(d_model_base)
                abs_lag = abs(lag)
                d_model_shifted[:-abs_lag] = d_model_base[abs_lag:]
                d_model_shifted[-abs_lag:] = d_model_base[-1]
                
            rho, p_val = spearmanr(d_model_shifted, d_brain)
            
            results_wide_lag.append({
                "Layer": lyr,
                "Network": net,
                "Lag_TR": lag,
                "Lag_Seconds": lag * 1.5,
                "Total_Delay_Seconds": 4.5 + (lag * 1.5),
                "spearman_rho": rho,
                "p_value": p_val
            })

df_wide = pd.DataFrame(results_wide_lag)

out_csv = BASE_DIR / "data/rsa_wide_lag_results_test.csv"
if not out_csv.parent.exists():
    out_csv = BASE_DIR / "rsa_wide_lag_results_test.csv"
df_wide.to_csv(out_csv, index=False)
print(f"\nSaved Wide RSA Lag results to {out_csv} ({len(df_wide)} rows)")

# Generate 4-Panel Plot
fig, axes = plt.subplots(2, 2, figsize=(16, 10), sharex=True, sharey=True)
layers = [6, 12, 18, 24]

for idx, lyr in enumerate(layers):
    ax = axes[idx // 2, idx % 2]
    sub_df = df_wide[df_wide["Layer"] == lyr]
    
    key_nets = sorted(list(set([
    f.name.replace(f"{sample_sub}_", "").replace("_network_data.npy", "")
    for f in all_files if f.name.startswith(sample_sub)])))

    for net in key_nets:
        net_df = sub_df[sub_df["Network"] == net].sort_values("Lag_TR")
        lw = 2.5 if net == "DorsAttnA" else 1.5
        ax.plot(net_df["Lag_Seconds"], net_df["spearman_rho"], marker='.', label=net, linewidth=lw)
        
    ax.axvline(0, color='gray', linestyle='--', alpha=0.7, label='Baseline (+4.5s)')
    ax.axhline(0, color='black', linestyle=':', alpha=0.5)
    ax.set_title(f"Layer {lyr:02d}", fontsize=12, fontweight='bold')
    ax.set_ylabel("Spearman rho")
    ax.grid(True, linestyle=':', alpha=0.5)
    if idx >= 2:
        ax.set_xlabel("Lag Relative to +4.5s Baseline (Seconds)")

handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 1.02), ncol=7, frameon=True)
fig.suptitle("Wide RSA Lag Scan (-30s to +30s Window): Context Alignment Boundary Test", fontsize=14, fontweight='bold', y=1.05)
plt.tight_layout()

plot_out = BASE_DIR / "data/rsa_wide_lag_plot_TEST.png"
if not plot_out.parent.exists():
    plot_out = BASE_DIR / "rsa_wide_lag_plot_TEST.png"

plt.savefig(plot_out, dpi=200, bbox_inches="tight")
plt.close()
print(f"Saved Wide RSA Lag plot to {plot_out}")
