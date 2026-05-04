**Installation**
```
micromamba create -n transbind-greentf \
  python=3.10 \
  pytorch torchvision torchaudio pytorch-cuda=11.8 \
  -c pytorch -c nvidia -c conda-forge

micromamba activate transbind-greentf

pip install numpy scipy pandas biopython h5py tqdm matplotlib seaborn
```

**Data Preprocessing**

1. Convert input matrix to bed format for the bins
```
python3 matrix_to_bed.py
```
3. Build the dataset (train - Chr 1, 2, 5; test - Chr 4; validation - Chr 3)
```
python3 build_dataset.py
```
5. Split the TF sequences
```
bash split_tf_fasta.sh
```
7. TF embedding (ESM-DBP) : follow the original TransBind preprocessing (7_prediction.sh)
