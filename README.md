**Installation**
```
# Create the environment from the yml file
micromamba create -f environment.yml

# Activate it
micromamba activate transbind-greentf
```

**Data Preprocessing**

1. Convert the input matrix to bed format for the bins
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

**ESM-DBM TF features**
The TF features and mappings:
```
/scratch/bd2866/TransBind_GreenTF/data/processed/tf_features/
/scratch/bd2866/TransBind_GreenTF/data/processed/tf_to_feature_mapping_exact.json
```

**Training TransBind**
```
cd src/
python3 train.py
```
The output model will be created in the model/ directory.

**Testing**
```
cd src/
python3 test.py
```
Outputs:
```
evaluation.txt
transbind_per_tf_results.tsv
```
