import numpy as np
import pandas as pd
from pathlib import Path
import sys
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import ttest_rel
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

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

TARGET_LAYERS = [6, 12, 18, 24]
ALPHAS = [100.0, 10000.0]
N_TAPS = 5  # 5-tap FIR delays: 0s, 1.5s, 3.0s, 4.5s, 6.0s

def build_fir_features(X, n_taps=N_TAPS):
    n_samples, n_dim = X.shape
    X_fir = np.zeros((n_samples, n_taps * n_dim))
    for tap in range(n_taps):
        shifted = np.zeros_like(X)
        if tap == 0:
            shifted = X.copy()
        else:
            shifted[tap:] = X[:-tap]
            shifted[:tap] = X[:1]
        X_fir[:, tap * n_dim:(tap + 1) * n_dim] = shifted
    return X_fir

def evaluate_fir_pca_vectorized(affair_X, paranoia_X, net_name, variance_cutoff=0.95):
    affair_fir = build_fir_features(affair_X, n_taps=N_TAPS)
    paranoia_fir = build_fir_features(paranoia_X, n_taps=N_TAPS)
    
    # 95% Variance PCA on FIR features
    scaler_aff = StandardScaler()
    X_aff_scaled = scaler_aff.fit_transform(affair_fir)
    pca_aff = PCA(n_components=variance_cutoff, svd_solver='full')
    X_aff_pca = pca_aff.fit_transform(X_aff_scaled)
    
    scaler_par = StandardScaler()
    X_par_scaled = scaler_par.fit_transform(paranoia_fir)
    pca_par = PCA(n_components=variance_cutoff, svd_solver='full')
    X_par_pca = pca_par.fit_transform(X_par_scaled)
    
    affair_Y_list = [np.load(net_dir / f"{sub}_{net_name}_network_data.npy").T for sub in affair_subs if (net_dir / f"{sub}_{net_name}_network_data.npy").exists()]
    paranoia_Y_list = [np.load(net_dir / f"{sub}_{net_name}_network_data.npy").T for sub in paranoia_subs if (net_dir / f"{sub}_{net_name}_network_data.npy").exists()]
    
    kf = KFold(n_splits=5, shuffle=False)
    
    def run_cv(X_feat, Y_list):
        n_subs = len(Y_list)
        if n_subs == 0: return np.array([])
        n_parcels = Y_list[0].shape[1]
        
        Y_stacked = np.hstack(Y_list)
        y_pred_stacked = np.zeros_like(Y_stacked)
        
        for train_idx, test_idx in kf.split(X_feat):
            scaler_X = StandardScaler()
            X_tr = scaler_X.fit_transform(X_feat[train_idx])
            X_te = scaler_X.transform(X_feat[test_idx])
            
            scaler_Y = StandardScaler()
            Y_tr = scaler_Y.fit_transform(Y_stacked[train_idx])
            
            model = RidgeCV(alphas=ALPHAS)
            model.fit(X_tr, Y_tr)
            y_pred_stacked[test_idx] = model.predict(X_te)
            
        sub_r_list = []
        for s in range(n_subs):
            sub_Y = Y_stacked[:, s * n_parcels:(s + 1) * n_parcels]
            sub_pred = y_pred_stacked[:, s * n_parcels:(s + 1) * n_parcels]
            corrs = []
            for p in range(n_parcels):
                r_mat = np.corrcoef(sub_Y[:, p], sub_pred[:, p])
                r = r_mat[0, 1]
                if not np.isnan(r):
                    corrs.append(r)
            if corrs:
                sub_r_list.append(np.mean(corrs))
        return np.array(sub_r_list)

    r_aff_matched = run_cv(X_aff_pca, affair_Y_list)
    r_aff_swapped = run_cv(X_par_pca, affair_Y_list)
    
    r_par_matched = run_cv(X_par_pca, paranoia_Y_list)
    r_par_swapped = run_cv(X_aff_pca, paranoia_Y_list)
    
    r_matched_all = np.concatenate([r_aff_matched, r_par_matched])
    r_swapped_all = np.concatenate([r_aff_swapped, r_par_swapped])
    
    delta_r = r_matched_all - r_swapped_all
    t_stat, p_val = ttest_rel(r_matched_all, r_swapped_all)
    
    return np.mean(r_matched_all), np.mean(r_swapped_all), np.mean(delta_r), p_val

all_layer_results = []

for lyr in TARGET_LAYERS:
    print("\n" + "=" * 65)
    print(f"EVALUATING LAYER {lyr:02d} (5-TAP FIR + VECTORIZED 95% PCA + RIDGECV)")
    print("=" * 65)
    
    affair_X = np.load(BASE_DIR / f"affair_tr_features_layer{lyr}.npy")
    paranoia_X = np.load(BASE_DIR / f"paranoia_tr_features_layer{lyr}.npy")
    
    for net in net_names:
        mean_match, mean_swap, mean_delta, p_val = evaluate_fir_pca_vectorized(affair_X, paranoia_X, net)
        
        all_layer_results.append({
            "Layer": lyr,
            "Network": net,
            "r_matched": mean_match,
            "r_swapped": mean_swap,
            "delta_r": mean_delta,
            "p_value": p_val
        })
        
        print(f"L{lyr:02d} | Net: {net:<12} | Matched r: {mean_match:.4f} | Swapped r: {mean_swap:.4f} | Delta r: {mean_delta:+.4f} | p: {p_val:.4f}")

df_all = pd.DataFrame(all_layer_results)
out_csv = BASE_DIR / "data/fir_pca_vectorized_encoding_results.csv"
if not out_csv.parent.exists():
    out_csv = BASE_DIR / "fir_pca_vectorized_encoding_results.csv"
df_all.to_csv(out_csv, index=False)
print(f"\nSaved FIR + Vectorized 95% PCA summary to {out_csv}")

# IN-CODE LOCAL PLOTTING
print("Generating local plot...")
pivot_delta = df_all.pivot(index="Network", columns="Layer", values="delta_r")
pivot_p = df_all.pivot(index="Network", columns="Layer", values="p_value")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 8))
sns.heatmap(pivot_delta, annot=True, fmt="+.4f", cmap="vlag", center=0, ax=ax1, cbar_kws={"label": "Delta r"})
ax1.set_title("Delta r (Matched - Swapped)")
ax1.set_xlabel("Transformer Layer")

sns.heatmap(pivot_p, annot=True, fmt=".3f", cmap="Blues_r", vmin=0, vmax=0.5, ax=ax2, cbar_kws={"label": "p-value"})
ax2.set_title("p-values (Paired t-test)")
ax2.set_xlabel("Transformer Layer")

fig.suptitle("Multi-Tap FIR + 95% PCA Encoding Model Results", fontsize=14, fontweight="bold", y=0.98)
plt.tight_layout()

plot_out = BASE_DIR / "fir_pca_results_plot.png"
plt.savefig(plot_out, dpi=200, bbox_inches="tight")
plt.close()
print(f"Saved local figure to {plot_out}")
