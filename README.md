**Installation**
```
micromamba create -n transbind-greentf \
  python=3.10 \
  pytorch torchvision torchaudio pytorch-cuda=11.8 \
  -c pytorch -c nvidia -c conda-forge

micromamba activate transbind-greentf

pip install numpy scipy pandas biopython h5py tqdm matplotlib seaborn
```
