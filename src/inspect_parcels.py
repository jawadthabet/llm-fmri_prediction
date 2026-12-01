import numpy as np
from pathlib import Path

# Search for extracted parcel directories
data_dir = Path("data")

dirs_to_check = []
for p in data_dir.rglob("*"):
    if p.is_dir() and ("02_extract_parcels_native" in p.name or "03_network_data_native" in p.name):
        dirs_to_check.append(p)

print("Found parcel / network directories:")
for d in dirs_to_check:
    print(" -", d)

# Inspect a sample subject file from each directory found
for d in dirs_to_check:
    npy_files = sorted(list(d.glob("*.npy")))
    print("\n" + "=" * 50)
    print(f"Directory: {d}")
    print(f"Total .npy files found: {len(npy_files)}")
    
    if npy_files:
        sample_file = npy_files[0]
        sample_data = np.load(sample_file)
        print(f"Sample file: {sample_file.name}")
        print(f"Array shape: {sample_data.shape}")
        print(f"Data type: {sample_data.dtype}")
        print(f"Min: {sample_data.min():.4f}, Max: {sample_data.max():.4f}, Mean: {sample_data.mean():.4f}")
