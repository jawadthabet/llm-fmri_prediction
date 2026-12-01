import torch
import numpy as np
import pandas as pd
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM

# 1. Load CSV and reconstruct narrative text from segments
csv_path = Path("data/08_stimuli_annot_bin_1s/word_annotations_exact_timing.csv")
if not csv_path.exists():
    csv_path = list(Path("data").rglob("word_annotations_exact_timing.csv"))

df = pd.read_csv(csv_path)
unique_df = df.drop_duplicates(subset=["segment_onset_seconds"])
segments = [str(s).strip() for s in unique_df["segment_text"].tolist() if pd.notna(s)]
story_text = " ".join(segments)

words = story_text.split()
print(f"Loaded {len(segments)} unique segments ({len(words)} total words).")

# 2. Setup Model and Tokenizer
model_name = "Qwen/Qwen2.5-1.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map="auto",
    output_hidden_states=True,
    torch_dtype="auto"
)

# 3. Define Context Priors
affair_prior = "The following is a story about a secret affair: "
paranoia_prior = "The following is a story about a paranoid delusion: "

def extract_word_states(prior_text, word_list, layer_idx=18):
    full_text = prior_text + " " + " ".join(word_list)
    encoding = tokenizer(full_text, return_offsets_mapping=True, return_tensors="pt")
    input_ids = encoding["input_ids"].to(model.device)
    
    # CRITICAL FIX: Add [0] to select the first (and only) item in the batch
    offsets = encoding["offset_mapping"][0].cpu().numpy()
    prior_char_len = len(prior_text) + 1
    
    with torch.no_grad():
        outputs = model(input_ids)
        # CRITICAL FIX: Select layer AND strip batch dimension [0]
        hidden_states = outputs.hidden_states[layer_idx][0].float().cpu().numpy()
        
    word_vectors = []
    current_char_idx = prior_char_len
    
    for word in word_list:
        word_start = current_char_idx
        word_end = word_start + len(word)
        
        matching_indices = []
        for idx, (tok_start, tok_end) in enumerate(offsets):
            if tok_start >= prior_char_len:
                if tok_start < word_end and tok_end > word_start:
                    matching_indices.append(idx)
                    
        if len(matching_indices) > 0:
            vec = hidden_states[matching_indices].mean(axis=0)
        else:
            # Fallback to nearest token if character alignment misses punctuation
            closest_idx = np.argmin(np.abs(offsets[:, 0] - word_start))
            vec = hidden_states[closest_idx]
            
        word_vectors.append(vec)
        current_char_idx = word_end + 1
        
    return np.array(word_vectors)

# 4. Extract Hidden States
print("Extracting affair context features...")
affair_states = extract_word_states(affair_prior, words, layer_idx=18)

print("Extracting paranoia context features...")
paranoia_states = extract_word_states(paranoia_prior, words, layer_idx=18)

print("Affair feature shape:", affair_states.shape)
print("Paranoia feature shape:", paranoia_states.shape)

# 5. Save output features
np.save("data/affair_states.npy", affair_states)
np.save("data/paranoia_states.npy", paranoia_states)
print("Saved feature arrays to data/affair_states.npy and data/paranoia_states.npy!")