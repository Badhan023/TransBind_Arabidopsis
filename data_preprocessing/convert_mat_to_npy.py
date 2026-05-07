import os
import numpy as np
import scipy.io as sio


def convert_mat_to_npy(mat_path, x_key, y_key, output_prefix):
    """
    Convert a .mat file to .npy files (X and y)

    Args:
        mat_path (str): path to .mat file
        x_key (str): key for input data
        y_key (str): key for labels
        output_prefix (str): prefix for output files
    """
    print(f"\nLoading: {mat_path}")
    data = sio.loadmat(mat_path)

    X = data[x_key]
    y = data[y_key]

    print(f"Shape X: {X.shape}")
    print(f"Shape y: {y.shape}")

    np.save(f"{output_prefix}_X.npy", X)
    np.save(f"{output_prefix}_y.npy", y)

    print(f"Saved: {output_prefix}_X.npy")
    print(f"Saved: {output_prefix}_y.npy")


def main():
    DATA_DIR = "/scratch/bd2866/TransBind_GreenTF/data"

    # Train
    convert_mat_to_npy(
        mat_path=os.path.join(DATA_DIR, "train.mat"),
        x_key="trainxdata",
        y_key="traindata",
        output_prefix=os.path.join(DATA_DIR, "train")
    )

    # Validation
    convert_mat_to_npy(
        mat_path=os.path.join(DATA_DIR, "valid.mat"),
        x_key="validxdata",
        y_key="validdata",
        output_prefix=os.path.join(DATA_DIR, "valid")
    )

    # Test
    convert_mat_to_npy(
        mat_path=os.path.join(DATA_DIR, "test.mat"),
        x_key="testxdata",
        y_key="testdata",
        output_prefix=os.path.join(DATA_DIR, "test")
    )

    print("\nAll conversions completed successfully.")


if __name__ == "__main__":
    main()