import numpy as np
import pandas as pd
from Bio import SeqIO
import scipy.io as sio

# =========================
# CONFIG
# =========================
BED_FILE = "/scratch/bd2866/GreenTF_dataset/GreenTF_bins.bed"
MATRIX_FILE = "/scratch/bd2866/GreenTF_dataset/matrix_filtered_201_241.tsv"
GENOME_FILE = "/scratch/bd2866/GreenTF_dataset/TAIR10_GENOME_FASTA"

WINDOW_SIZE = 1000

TRAIN_CHR = ["1", "2", "5"]
VAL_CHR   = ["3"]
TEST_CHR  = ["4"]

# =========================
# ONE-HOT ENCODING
# =========================
def one_hot(seq):
    mapping = {
        'A':[1,0,0,0],
        'C':[0,1,0,0],
        'G':[0,0,1,0],
        'T':[0,0,0,1],
        'N':[0,0,0,0]
    }
    return np.array([mapping.get(b, [0,0,0,0]) for b in seq], dtype=np.uint8)

# =========================
# REVERSE COMPLEMENT
# =========================
def reverse_complement(seq):
    complement = str.maketrans("ACGT", "TGCA")
    return seq.translate(complement)[::-1]

# =========================
# LOAD GENOME
# =========================
print("Loading genome...")
genome = {}
for record in SeqIO.parse(GENOME_FILE, "fasta"):
    chrom = record.id.split()[0]   # FIX: handle FASTA header
    genome[chrom] = str(record.seq).upper()

print("Genome chromosomes:", list(genome.keys()))

# =========================
# LOAD BED + LABELS
# =========================
bed = pd.read_csv(BED_FILE, sep="\t", header=None)
bed.columns = ["chr", "start", "end", "id"]

df = pd.read_csv(MATRIX_FILE, sep="\t")
labels = df.iloc[:, 1:].values
label_cols = df.columns[1:]

assert len(bed) == len(labels)

# =========================
# BUILD DATA
# =========================
X = []
y = []
chroms_expanded = []

print("Building sequences...")

for i, row in bed.iterrows():

    chr_name = row["chr"]

    # FIX: normalize chromosome name (chr1 → 1)
    chr_name = chr_name.replace("chr", "")

    if chr_name not in genome:
        continue

    start = int(row["start"])
    end = int(row["end"])

    seq = genome[chr_name]
    chr_len = len(seq)

    # midpoint window
    center = (start + end) // 2
    win_start = center - WINDOW_SIZE // 2

    # boundary correction
    if win_start < 0:
        win_start = 0
    if win_start + WINDOW_SIZE > chr_len:
        win_start = chr_len - WINDOW_SIZE

    window_seq = seq[win_start:win_start + WINDOW_SIZE]

    if len(window_seq) != WINDOW_SIZE:
        continue

    # TEMP: disable N filtering for debugging (enable later if needed)
    # if "N" in window_seq:
    #     continue

    # forward
    X.append(one_hot(window_seq))
    y.append(labels[i])
    chroms_expanded.append(chr_name)

    # reverse complement
    rc_seq = reverse_complement(window_seq)
    X.append(one_hot(rc_seq))
    y.append(labels[i])
    chroms_expanded.append(chr_name)

    if i % 10000 == 0:
        print(f"{i}/{len(bed)} | collected: {len(X)}")

# =========================
# FINAL ARRAYS
# =========================
X = np.array(X, dtype=np.uint8)
y = np.array(y, dtype=np.uint8)
chroms = np.array(chroms_expanded)

print("Final shapes:", X.shape, y.shape)

# =========================
# SPLIT
# =========================
train_mask = np.isin(chroms, TRAIN_CHR)
val_mask   = np.isin(chroms, VAL_CHR)
test_mask  = np.isin(chroms, TEST_CHR)

X_train, y_train = X[train_mask], y[train_mask]
X_val, y_val     = X[val_mask], y[val_mask]
X_test, y_test   = X[test_mask], y[test_mask]

print("Train:", X_train.shape)
print("Val:",   X_val.shape)
print("Test:",  X_test.shape)

# =========================
# SAVE MAT FILES
# =========================
print("Saving .mat files...")

sio.savemat("/scratch/bd2866/TransBind_GreenTF/data/train.mat", {
    "trainxdata": X_train,
    "traindata": y_train
})

sio.savemat("/scratch/bd2866/TransBind_GreenTF/data/valid.mat", {
    "validxdata": X_val,
    "validdata": y_val
})

sio.savemat("/scratch/bd2866/TransBind_GreenTF/data/test.mat", {
    "testxdata": X_test,
    "testdata": y_test
})

# =========================
# SAVE LABEL ORDER
# =========================
with open("/scratch/bd2866/TransBind_GreenTF/data/label_columns.txt", "w") as f:
    for col in label_cols:
        f.write(col + "\n")

print("Done.")