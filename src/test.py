import os
import json
import numpy as np
import h5py
import torch
from sklearn.metrics import roc_auc_score, average_precision_score

from train import ProteinAware_TransBind


# ======================================================
# PATHS
# ======================================================
CHECKPOINT_PATH = "/scratch/bd2866/TransBind_GreenTF/model/best-v5.ckpt"

MAPPING_FILE = "/scratch/bd2866/TransBind_GreenTF/data/processed/tf_to_feature_mapping_exact.json"

FEATURES_DIR = "/scratch/bd2866/TransBind_GreenTF/data/processed/tf_features/"

TEST_FILE = "/scratch/bd2866/TransBind_GreenTF/data/test.mat"



# ======================================================
# LOAD MODEL
# ======================================================
print("Loading trained model...")

model = ProteinAware_TransBind.load_from_checkpoint(
    CHECKPOINT_PATH,
    mapping_file=MAPPING_FILE,
    features_dir=FEATURES_DIR
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = model.to(device)
model.eval()

print(f"Model loaded on: {device}")

# Get number of TFs dynamically
num_tfs = model.num_tfs

print(f"Number of TFs: {num_tfs}")


# ======================================================
# LOAD TEST DATA
# ======================================================
print("Loading test data...")

X_test = np.load(
    "/scratch/bd2866/TransBind_GreenTF/data/test_X.npy",
    mmap_mode='r'
)

y_test = np.load(
    "/scratch/bd2866/TransBind_GreenTF/data/test_y.npy",
    mmap_mode='r'
)

print(f"X_test shape: {X_test.shape}")
print(f"y_test shape: {y_test.shape}")

# Sanity check
assert y_test.shape[1] == num_tfs, \
    f"Label mismatch: y_test has {y_test.shape[1]}, model expects {num_tfs}"

# Keep on CPU initially
X_test_tensor = torch.FloatTensor(X_test)


# ======================================================
# PREDICTION
# ======================================================
print("Running inference...")

batch_size = 128

preds = []

with torch.no_grad():

    for i in range(0, len(X_test_tensor), batch_size):

        batch = X_test_tensor[i:i + batch_size].to(device)

        logits = model(batch)

        prob = torch.sigmoid(logits).cpu().numpy()

        preds.append(prob)

        if (i // batch_size + 1) % 10 == 0:
            print(f"Processed {i + len(batch)}/{len(X_test_tensor)}")

pred_y = np.concatenate(preds, axis=0)

print(f"Prediction shape: {pred_y.shape}")


# ======================================================
# METRICS
# ======================================================
print("Computing metrics...")

roc_scores = []
pr_scores = []

for i in range(num_tfs):

    try:

        # Need both positive and negative labels
        if len(np.unique(y_test[:, i])) > 1:

            roc = roc_auc_score(
                y_test[:, i],
                pred_y[:, i]
            )

            pr = average_precision_score(
                y_test[:, i],
                pred_y[:, i]
            )

            roc_scores.append(roc)
            pr_scores.append(pr)

        else:
            roc_scores.append(np.nan)
            pr_scores.append(np.nan)

    except Exception as e:

        print(f"TF {i} failed: {e}")

        roc_scores.append(np.nan)
        pr_scores.append(np.nan)


# ======================================================
# SUMMARY
# ======================================================
avg_roc = np.nanmean(roc_scores)
avg_pr = np.nanmean(pr_scores)

median_roc = np.nanmedian(roc_scores)
median_pr = np.nanmedian(pr_scores)

valid_count = np.sum(~np.isnan(roc_scores))

EVAL_FILE = "/scratch/bd2866/TransBind_GreenTF/evaluation.txt"

with open(EVAL_FILE, "w") as f:

    f.write("Evaluation Summary\n")
    f.write("==================\n")

    f.write(f"Average ROC AUC: {avg_roc:.6f}\n")
    f.write(f"Average PR AUC: {avg_pr:.6f}\n")

    f.write(f"Median ROC AUC: {median_roc:.6f}\n")
    f.write(f"Median PR AUC: {median_pr:.6f}\n")

    f.write(f"Valid TFs: {valid_count}/{num_tfs}\n")


# ======================================================
# SAVE PER-TF RESULTS
# ======================================================
PER_TF_FILE = "/scratch/bd2866/TransBind_GreenTF/transbind_per_tf_result.tsv"

with open(PER_TF_FILE, "w") as f:

    f.write("TF_Index\tROC_AUC\tPR_AUC\n")

    for i in range(num_tfs):

        f.write(
            f"{i}\t{roc_scores[i]}\t{pr_scores[i]}\n"
        )


# ======================================================
# PRINT SUMMARY
# ======================================================
print("\n" + "=" * 60)
print("TEST PERFORMANCE")
print("=" * 60)

print(f"Average ROC AUC : {avg_roc:.5f}")
print(f"Average PR AUC  : {avg_pr:.5f}")

print(f"Median ROC AUC  : {median_roc:.5f}")
print(f"Median PR AUC   : {median_pr:.5f}")

print(f"Valid TFs       : {valid_count}/{num_tfs}")

print("=" * 60)

print(f"\nSummary saved to:")
print(EVAL_FILE)

print(f"\nPer-TF results saved to:")
print(PER_TF_FILE)