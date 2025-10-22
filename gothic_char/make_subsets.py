import os, shutil, pickle, numpy as np

base = os.path.dirname(__file__)
train_bin = os.path.join(base, "train.bin")
val_bin   = os.path.join(base, "val.bin")
meta_pkl  = os.path.join(base, "meta.pkl")

assert os.path.exists(train_bin) and os.path.exists(val_bin) and os.path.exists(meta_pkl), \
    "missing data."

sizes = [10_000, 50_000, 100_000, 200_000, 400_000] # dataset size breakup
train_ids = np.memmap(train_bin, dtype=np.uint16, mode="r")
N_total = len(train_ids)
print(f"Base train has {N_total:,} chars")

for N in sizes:
    N = min(N, N_total)
    name = f"gothic_char_{N//1000}k"
    out_dir = os.path.join(os.path.dirname(base), name)
    os.makedirs(out_dir, exist_ok=True)
    # write truncated train.bin
    subset = np.array(train_ids[:N], dtype=np.uint16)
    subset.tofile(os.path.join(out_dir, "train.bin"))
    # reuse the same val.bin and meta.pkl
    shutil.copy2(val_bin, os.path.join(out_dir,"val.bin"))
    shutil.copy2(meta_pkl, os.path.join(out_dir,"meta.pkl"))
    print(f"Wrote {name} with {N:,} chars")
