import os
import shutil
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger, CSVLogger
import json
from pytorch_lightning.callbacks import EarlyStopping

torch.set_float32_matmul_precision('medium')


# ======================================================
# DATASET
# ======================================================
class TransBindDataset(Dataset):
    def __init__(self, X, y):
        self.X = X    # keep as numpy
        self.y = y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return (
            torch.from_numpy(self.X[idx]).float(),
            torch.from_numpy(self.y[idx]).float()
        )


# ======================================================
# PROTEIN FEATURE LOADER
# ======================================================
class ProteinFeatureLoader:
    def __init__(self, mapping_file, features_dir):
        self.mapping_file = mapping_file
        self.features_dir = features_dir
        self.load_mapping()
        self.load_protein_features()

    def load_mapping(self):
        with open(self.mapping_file, 'r') as f:
            self.mapping_data = json.load(f)

        self.tf_labels = self.mapping_data["tf_metadata"]["tf_labels"]
        self.tf_to_feature = self.mapping_data["tf_to_feature_mapping"]
        self.feature_files = self.mapping_data["feature_metadata"]["feature_files"]

        print(f"Loaded {len(self.tf_labels)} TFs")

    def load_single_feature_file(self, feature_file):
        path = os.path.join(self.features_dir, feature_file)
    
        data = np.loadtxt(path)
    
        # ensure 1D vector
        if len(data.shape) > 1:
            return data.mean(axis=0)
    
        return data

    def load_protein_features(self):
        print("Loading protein features...")

        sample = self.load_single_feature_file(self.feature_files[0])
        dim = len(sample)

        self.feature_matrix = np.zeros((len(self.feature_files), dim))

        for i, f in enumerate(self.feature_files):
            self.feature_matrix[i] = self.load_single_feature_file(f)

        print(f"Feature matrix: {self.feature_matrix.shape}")

    def get_tf_feature_matrix(self):
        num_tfs = len(self.tf_labels)
        dim = self.feature_matrix.shape[1]

        tf_matrix = np.zeros((num_tfs, dim))

        for i, fid in enumerate(self.tf_to_feature):
            tf_matrix[i] = self.feature_matrix[fid]

        return tf_matrix


# ======================================================
# MODEL
# ======================================================
class ProteinAware_TransBind(pl.LightningModule):
    def __init__(self, mapping_file, features_dir):
        super().__init__()

        loader = ProteinFeatureLoader(mapping_file, features_dir)
        tf_matrix = loader.get_tf_feature_matrix()

        self.num_tfs = tf_matrix.shape[0]
        self.register_buffer("tf_features", torch.FloatTensor(tf_matrix))

        # DNA encoder
        self.conv1d = nn.Conv1d(4, 320, 26)
        self.pool = nn.MaxPool1d(13)
        self.dropout = nn.Dropout(0.088)

        self.lstm = nn.LSTM(
            320, 160,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=0.088
        )

        self.transformer = nn.TransformerEncoderLayer(
            d_model=320,
            nhead=16,
            dim_feedforward=1024,
            batch_first=True
        )

        self.cross_attention = nn.MultiheadAttention(
            embed_dim=320,
            num_heads=16,
            batch_first=True
        )

        self.protein_proj = nn.Linear(1280, 320)

        self.fc1 = nn.Linear(640, 1024)
        self.fc2 = nn.Linear(1024, self.num_tfs)

        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.criterion = nn.BCEWithLogitsLoss()

    def forward(self, x):
        x = x.transpose(1, 2)  # (B, 4, 241)

        x = F.relu(self.conv1d(x))
        x = self.pool(x)
        x = self.dropout(x)

        x = x.transpose(1, 2)
        x, _ = self.lstm(x)
        x = self.transformer(x)

        dna_global = self.global_pool(x.transpose(1, 2)).squeeze(-1)

        tf = self.tf_features.unsqueeze(0).expand(x.size(0), -1, -1)
        tf = self.protein_proj(tf)

        attn, _ = self.cross_attention(tf, x, x)
        tf_context = attn.mean(dim=1)

        combined = torch.cat([dna_global, tf_context], dim=1)

        x = F.relu(self.fc1(combined))
        return self.fc2(x)

    def training_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = self.criterion(logits, y)
        self.log("train_loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = self.criterion(logits, y)
        self.log("val_loss", loss, prog_bar=True)

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=3e-4)


# ======================================================
# DATA MODULE
# ======================================================
class DataModule(pl.LightningDataModule):
    def __init__(self, data_dir):
        super().__init__()
        self.data_dir = data_dir

    def setup(self, stage=None):

        print("Loading NPY files (mmap)...")
    
        X_train = np.load(os.path.join(self.data_dir, "train_X.npy"), mmap_mode='r')
        y_train = np.load(os.path.join(self.data_dir, "train_y.npy"), mmap_mode='r')
    
        X_val = np.load(os.path.join(self.data_dir, "valid_X.npy"), mmap_mode='r')
        y_val = np.load(os.path.join(self.data_dir, "valid_y.npy"), mmap_mode='r')
    
        print("Train:", X_train.shape, y_train.shape)
        print("Val:", X_val.shape, y_val.shape)
    
        self.train_ds = TransBindDataset(X_train, y_train)
        self.val_ds = TransBindDataset(X_val, y_val)

    def train_dataloader(self):
        return DataLoader(
            self.train_ds,
            batch_size=256,        # large batch to saturate GPU
            shuffle=True,          # now safe with mmap
            num_workers=4,         # parallel data loading
            pin_memory=True,       # faster CPU → GPU transfer
            persistent_workers=True,  # keep workers alive
            prefetch_factor=2      # each worker preloads batches
        )
        
    def val_dataloader(self):
        return DataLoader(
            self.val_ds,
            batch_size=256,
            shuffle=False,         # always False for validation
            num_workers=4,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=2
        )


# ======================================================
# MAIN
# ======================================================
def main():

    DATA_DIR = "/scratch/bd2866/TransBind_GreenTF/data/"
    MAPPING_FILE = "/scratch/bd2866/TransBind_GreenTF/data/processed/tf_to_feature_mapping_exact.json"
    FEATURES_DIR = "/scratch/bd2866/TransBind_GreenTF/data/processed/tf_features/"
    MODEL_DIR = "/scratch/bd2866/TransBind_GreenTF/model/"

    os.makedirs(MODEL_DIR, exist_ok=True)

    print("STEP 1: Creating DataModule")
    data = DataModule(DATA_DIR)

    print("STEP 2: Running data.setup()")
    data.setup()
    print("STEP 2 DONE")

    print("STEP 3: Creating model")
    model = ProteinAware_TransBind(
        mapping_file=MAPPING_FILE,
        features_dir=FEATURES_DIR
    )
    print("STEP 3 DONE")

    checkpoint_callback = ModelCheckpoint(
        dirpath=MODEL_DIR,
        filename="best",
        monitor="val_loss",
        save_top_k=1,
        mode="min",
        save_last=True
    )
    
    early_stop_callback = EarlyStopping(
        monitor="val_loss",
        patience=3,
        mode="min"
    )

    print("STEP 4: Creating trainer")
    trainer = pl.Trainer(
        max_epochs=60,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        callbacks=[checkpoint_callback, early_stop_callback],
        log_every_n_steps=50
    )
    print("STEP 4 DONE")

    print("STEP 5: Starting training")
    trainer.fit(model, data)



if __name__ == "__main__":
    main()