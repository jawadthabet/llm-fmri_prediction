import numpy as np
import pandas as pd
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use('Agg')  # Headless backend
import matplotlib.pyplot as plt
import seaborn as sns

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

# Target Layer 12 (peak RSA layer)
LAYER = 12
affair_X = np.load(BASE_DIR / f"affair_tr_features_layer{LAYER}.npy")
paranoia_X = np.load(BASE_DIR / f"paranoia_tr_features_layer{LAYER}.npy")

norm_aff = np.linalg.norm(affair_X, axis=1, keepdims=True)
norm_par = np.linalg.norm(paranoia_X, axis=1, keepdims=True)
norm_aff[norm_aff == 0] = 1e-8
norm_par[norm_par == 0] = 1e-8

cos_sim_llm = np.sum((affair_X / norm_aff) * (paranoia_X / norm_par), axis=1)
d_model = 1.0 - cos_sim_llm

key_nets = ["DorsAttnA", "Language", "DefaultC", "VisualB"]
trajectory_data = {"TR": np.arange(len(d_model)), "Time_Seconds": np.arange(len(d_model)) * 1.5, "D_model_L12": d_model}

for net in key_nets:
    affair_Y_list = [np.load(net_dir / f"{sub}_{net}_network_data.npy").T for sub in affair_subs if (net_dir / f"{sub}_{net}_network_data.npy").exists()]
    paranoia_Y_list = [np.load(net_dir / f"{sub}_{net}_network_data.npy").T for sub in paranoia_subs if (net_dir / f"{sub}_{net}_network_data.npy").exists()]
    
    mean_Y_affair = np.mean(np.array(affair_Y_list), axis=0)
    mean_Y_paranoia = np.mean(np.array(paranoia_Y_list), axis=0)
    
    norm_ya = np.linalg.norm(mean_Y_affair, axis=1, keepdims=True)
    norm_yp = np.linalg.norm(mean_Y_paranoia, axis=1, keepdims=True)
    norm_ya[norm_ya == 0] = 1e-8
    norm_yp[norm_yp == 0] = 1e-8
    
    cos_sim_brain = np.sum((mean_Y_affair / norm_ya) * (mean_Y_paranoia / norm_yp), axis=1)
    d_brain = 1.0 - cos_sim_brain
    trajectory_data[f"D_brain_{net}"] = d_brain

df_traj = pd.DataFrame(trajectory_data)

out_csv = BASE_DIR / "data/rsa_trajectory_data.csv"
if not out_csv.parent.exists():
    out_csv = BASE_DIR / "rsa_trajectory_data.csv"
df_traj.to_csv(out_csv, index=False)
print(f"Saved trajectory data to {out_csv}")

# Standardize (z-score) for visual overlay comparison
def zscore(series):
    return (series - series.mean()) / series.std()

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10), sharex=True)

# Panel 1: Raw TR-level time series
ax1.plot(df_traj["Time_Seconds"], zscore(df_traj["D_model_L12"]), label="LLM Disparity (Layer 12)", color="black", linewidth=2.0)
ax1.plot(df_traj["Time_Seconds"], zscore(df_traj["D_brain_DorsAttnA"]), label="Brain Disparity (DorsAttnA)", color="#d55e00", alpha=0.7)
ax1.plot(df_traj["Time_Seconds"], zscore(df_traj["D_brain_Language"]), label="Brain Disparity (Language)", color="#0072b2", alpha=0.7)
ax1.set_title("Moment-by-Moment Temporal Disparity Trajectory (Raw TR-level)", fontsize=13, fontweight="bold")
ax1.set_ylabel("Standardized Disparity (z-score)")
ax1.grid(True, linestyle=":", alpha=0.5)
ax1.legend(loc="upper right")

# Panel 2: Rolling 10-TR smoothed trajectory (15s sliding window for macro-narrative scenes)
WINDOW = 10
ax2.plot(df_traj["Time_Seconds"], zscore(df_traj["D_model_L12"].rolling(WINDOW, min_periods=1).mean()), label="LLM Disparity (10-TR Smoothed)", color="black", linewidth=2.5)
ax2.plot(df_traj["Time_Seconds"], zscore(df_traj["D_brain_DorsAttnA"].rolling(WINDOW, min_periods=1).mean()), label="Brain Disparity (DorsAttnA)", color="#d55e00", linewidth=2.0)
ax2.plot(df_traj["Time_Seconds"], zscore(df_traj["D_brain_Language"].rolling(WINDOW, min_periods=1).mean()), label="Brain Disparity (Language)", color="#0072b2", linewidth=2.0)
ax2.plot(df_traj["Time_Seconds"], zscore(df_traj["D_brain_DefaultC"].rolling(WINDOW, min_periods=1).mean()), label="Brain Disparity (DefaultC)", color="#009e73", linewidth=2.0)

ax2.set_title("Macro-Narrative Trajectory (15s Rolling Window Smoothed)", fontsize=13, fontweight="bold")
ax2.set_xlabel("Story Time (Seconds)")
ax2.set_ylabel("Standardized Disparity (z-score)")
ax2.grid(True, linestyle=":", alpha=0.5)
ax2.legend(loc="upper right")

fig.suptitle("LLM Context Disparity vs. Human Brain Disparity Across Story Narrative (475 TRs)", fontsize=15, fontweight="bold", y=0.98)
plt.tight_layout()

plot_out = BASE_DIR / "data/rsa_trajectory_plot.png"
if not plot_out.parent.exists():
    plot_out = BASE_DIR / "rsa_trajectory_plot.png"

plt.savefig(plot_out, dpi=200, bbox_inches="tight")
plt.close()
print(f"Saved trajectory plot to {plot_out}")
