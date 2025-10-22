import os, glob, pickle
import kagglehub
import numpy as np

this_dir = os.path.dirname(__file__)
os.makedirs(this_dir, exist_ok=True)
input_file_path = os.path.join(this_dir, "input.txt")

#concatting all into a blob
dataset_root = kagglehub.dataset_download("charlesaverill/gothic-literature")

if not os.path.exists(input_file_path):
    texts = []
    for root, _, _ in os.walk(dataset_root):
        for fp in glob.glob(os.path.join(root, "*.txt")):
            try:

                with open(fp, "r", encoding="utf-8") as f:
                    texts.append(f.read())
            except UnicodeDecodeError:
                with open(fp, "r", encoding="latin-1", errors="ignore") as f:
                    texts.append(f.read())
    with open(input_file_path, "w", encoding="utf-8") as f:
        f.write("\n\n".join(texts))

# Splitting into val/train
with open(input_file_path, "r", encoding="utf-8") as f:
    data = f.read()
n = len(data)
train_data = data[: int(0.9 * n)]
val_data   = data[int(0.9 * n) :]

# need to make vocab which the shakespeare dataset already comes with
chars = sorted(list(set(data)))
vocab_size = len(chars)
stoi = {ch:i for i,ch in enumerate(chars)}
itos = {i:ch for i,ch in enumerate(chars)}
def encode(s): return [stoi[c] for c in s]
train_ids = np.array(encode(train_data), dtype=np.uint16)
val_ids   = np.array(encode(val_data),   dtype=np.uint16)

# write it in the same way as prepare in shakespeare-char
train_ids.tofile(os.path.join(this_dir, "train.bin"))
val_ids.tofile(os.path.join(this_dir, "val.bin"))
meta = {
    "vocab_size": vocab_size,
    "stoi": stoi,
    "itos": itos,
}
with open(os.path.join(this_dir, "meta.pkl"), "wb") as f:
    pickle.dump(meta, f)

print(f"vocab_size = {vocab_size}")
print(f"train has {len(train_ids):,} tokens")
print(f"val   has {len(val_ids):,} tokens")
