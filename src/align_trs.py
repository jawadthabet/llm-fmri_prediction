import numpy as np
import pandas as pd
from pathlib import Path

# 1. Load extracted word-level feature matrices
affair_words = np.load("data/affair_states.npy")
paranoia_words = np.load("data/paranoia_states.npy")

print("Loaded affair word states shape:", affair_words.shape)
print("Loaded paranoia word states shape:", paranoia_words.shape)

# 2. Load timing CSV and extract unique segment onsets
csv_path = Path("data/08_stimuli_annot_bin_1s/word_annotations_exact_timing.csv")
if not csv_path.exists():
    csv_path = list(Path("data").rglob("word_annotations_exact_timing.csv"))

df = pd.read_csv(csv_path)

unique_df = df.drop_duplicates(subset=["segment_onset_seconds"]).copy()
segments = [str(s).strip() for s in unique_df["segment_text"].tolist() if pd.notna(s)]
onsets = unique_df["segment_onset_seconds"].values

# Map individual words to segment onset times
word_list = []
word_onsets = []

for seg_text, seg_onset in zip(segments, onsets):
    seg_words = seg_text.split()
    for i, w in enumerate(seg_words):
        word_list.append(w)
        # Approximate onset time for words within each segment
        word_onsets.append(seg_onset + (i * 0.3))

word_onsets = np.array(word_onsets)
print(f"Total reconstructed words: {len(word_list)}, onsets shape: {word_onsets.shape}")

# 3. Aggregate word vectors into 475 TR scan windows (TR = 1.5s)
TR_DUR = 1.5
TOTAL_TRS = 475
N_FEATURES = affair_words.shape[1]

def aggregate_words_to_trs(word_vectors, word_onsets, total_trs=475, tr_dur=1.5):
    tr_vectors = np.zeros((total_trs, N_FEATURES))
    last_valid_vec = np.zeros(N_FEATURES)
    
    for tr in range(total_trs):
        tr_start = tr * tr_dur
        tr_end = (tr + 1) * tr_dur
        
        # Find words spoken within this 1.5s TR window
        mask = (word_onsets >= tr_start) & (word_onsets < tr_end)
        
        if np.any(mask):
            vec = word_vectors[mask].mean(axis=0)
            last_valid_vec = vec
        else:
            # Forward-fill silence/pauses with the last spoken word embedding
            vec = last_valid_vec
            
        tr_vectors[tr] = vec
        
    return tr_vectors

print("Aggregating word vectors into TR scan time points...")
affair_tr_raw = aggregate_words_to_trs(affair_words, word_onsets, TOTAL_TRS, TR_DUR)
paranoia_tr_raw = aggregate_words_to_trs(paranoia_words, word_onsets, TOTAL_TRS, TR_DUR)

# 4. Apply Hemodynamic Response Function (HRF) Lag (+3 TRs = 4.5 seconds)
HRF_LAG_TRS = 3

def apply_hrf_lag(tr_vectors, lag_trs=3):
    n_trs, n_feats = tr_vectors.shape
    shifted = np.zeros_like(tr_vectors)
    if lag_trs > 0:
        shifted[lag_trs:] = tr_vectors[:-lag_trs]
        shifted[:lag_trs] = tr_vectors[0]
    return shifted

affair_tr_shifted = apply_hrf_lag(affair_tr_raw, lag_trs=HRF_LAG_TRS)
paranoia_tr_shifted = apply_hrf_lag(paranoia_tr_raw, lag_trs=HRF_LAG_TRS)

print("TR-aligned affair features shape:", affair_tr_shifted.shape)
print("TR-aligned paranoia features shape:", paranoia_tr_shifted.shape)

# 5. Save TR-aligned feature arrays
np.save("data/affair_tr_features.npy", affair_tr_shifted)
np.save("data/paranoia_tr_features.npy", paranoia_tr_shifted)
print("Saved TR-aligned feature arrays to data/affair_tr_features.npy and data/paranoia_tr_features.npy!")
