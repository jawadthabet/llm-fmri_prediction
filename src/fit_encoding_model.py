import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import ttest_rel, PearsonRConstantInputWarning
import warnings
warnings.filterwarnings("ignore", category=PearsonRConstantInputWarning)

from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

# 1. Load TR-aligned LLM feature matrices (475, 1536)
affair_X = np.load("data/affair_tr_features.npy")
paranoia_X = np.load("data/paranoia_tr_features.npy")

print(f"Loaded Affair LLM features shape: {affair_X.shape}")
print(f"Loaded Paranoia LLM features shape: {paranoia_X.shape}")

# 2. Read Subject IDs
def load_subject_ids(file_path):
    with open(file_path, "r") as f:
        content = f.read()
    import re
    subs = re.findall(r"sub-\d+", content)
    return sorted(list(set(subs)))

affair_subs = load_subject_ids("affair_ids.txt")
paranoia_subs = load_subject_ids("paranoia_ids.txt")

print(f"Found {len(affair_subs)} Affair subjects and {len(paranoia_subs)} Paranoia subjects.")

# 3. Locate network files directory
net_dir = Path("data/03_network_data_native")
if not net_dir.exists():
    net_dir = list(Path("data").rglob("03_network_data_native"))

all_files = list(net_dir.glob("*.npy"))
sample_sub = affair_subs[0]
net_names = []
for f in all_files:
    if f.name.startswith(sample_sub):
        net_name = f.name.replace(f"{sample_sub}_", "").replace("_network_data.npy", "")
        net_names.append(net_name)

net_names = sorted(net_names)
print(f"Identified {len(net_names)} networks in atlas:\n", net_names)

# 4. Cross-Validated Ridge Evaluation Function
def evaluate_ridge_prediction(X_mat, Y_mat, n_splits=5, alpha=100.0):
    kf = KFold(n_splits=n_splits, shuffle=False)
    n_trs, n_parcels = Y_mat.shape
    y_pred = np.zeros_like(Y_mat)
    
    for train_idx, test_idx in kf.split(X_mat):
        scaler_X = StandardScaler()
        X_train = scaler_X.fit_transform(X_mat[train_idx])
        X_test = scaler_X.transform(X_mat[test_idx])
        
        scaler_Y = StandardScaler()
        Y_train = scaler_Y.fit_transform(Y_mat[train_idx])
        
        model = Ridge(alpha=alpha)
        model.fit(X_train, Y_train)
        
        y_pred[test_idx] = model.predict(X_test)
        
    # Compute mean Pearson r across parcels
    corrs = []
    for p in range(n_parcels):
        r = np.corrcoef(Y_mat[:, p], y_pred[:, p])[0, 1]
        if not np.isnan(r):
            corrs.append(r)
            
    return np.mean(corrs) if corrs else 0.0

# 5. Run Matched vs. Swapped Encoding Test Across Networks
print("\n" + "=" * 60)
print("RUNNING MATCHED VS. SWAPPED ENCODING MODEL TEST")
print("=" * 60)

results = []

for net in net_names:
    r_matched_all = []
    r_swapped_all = []
    
    # Process Affair Group
    for sub in affair_subs:
        fpath = net_dir / f"{sub}_{net}_network_data.npy"
        if not fpath.exists():
            continue
        brain_Y = np.load(fpath).T
        
        r_match = evaluate_ridge_prediction(affair_X, brain_Y)
        r_swap = evaluate_ridge_prediction(paranoia_X, brain_Y)
        
        r_matched_all.append(r_match)
        r_swapped_all.append(r_swap)
        
    # Process Paranoia Group
    for sub in paranoia_subs:
        fpath = net_dir / f"{sub}_{net}_network_data.npy"
        if not fpath.exists():
            continue
        brain_Y = np.load(fpath).T
        
        r_match = evaluate_ridge_prediction(paranoia_X, brain_Y)
        r_swap = evaluate_ridge_prediction(affair_X, brain_Y)
        
        r_matched_all.append(r_match)
        r_swapped_all.append(r_swap)
        
    r_matched_all = np.array(r_matched_all)
    r_swapped_all = np.array(r_swapped_all)
    
    delta_r = r_matched_all - r_swapped_all
    mean_match = np.mean(r_matched_all)
    mean_swap = np.mean(r_swapped_all)
    mean_delta = np.mean(delta_r)
    
    t_stat, p_val = ttest_rel(r_matched_all, r_swapped_all)
    
    results.append({
        "Network": net,
        "r_matched": mean_match,
        "r_swapped": mean_swap,
        "delta_r": mean_delta,
        "t_stat": t_stat,
        "p_value": p_val
    })
    
    print(f"Network: {net:<15} | Matched r: {mean_match:.4f} | Swapped r: {mean_swap:.4f} | Delta r: {mean_delta:+.4f} | p-val: {p_val:.4f}")

# 6. Summary DataFrame
df_res = pd.DataFrame(results).sort_values(by="delta_r", ascending=False)
df_res.to_csv("data/encoding_results_summary.csv", index=False)
print("\nSaved encoding results summary to data/encoding_results_summary.csv")
