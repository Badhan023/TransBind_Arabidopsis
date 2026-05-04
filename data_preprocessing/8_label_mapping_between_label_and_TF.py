#!/usr/bin/env python3
import pandas as pd
import os
import json
import shutil

class ArabidopsisTFFeatureMapper:
    def __init__(self, 
                 feature_index_file="/scratch/bd2866/TransBind_GreenTF/data/feature_names.tsv",
                 deepsea_data_dir="/scratch/bd2866/TransBind_GreenTF/data/processed",
                 final_features_dir="/scratch/bd2866/TransBind_GreenTF/data/predictions"):
        
        self.feature_index_file = feature_index_file
        self.deepsea_data_dir = deepsea_data_dir
        self.final_features_dir = final_features_dir
        self.tf_features_dir = os.path.join(deepsea_data_dir, "tf_features")
        os.makedirs(self.tf_features_dir, exist_ok=True)

    # --------------------------
    # Extract AT_ID from label
    # --------------------------
    def extract_atid(self, full_name):
        parts = full_name.split('_')
        if len(parts) < 3:
            return None
        return parts[2].strip()

    # --------------------------
    # Match .fea file directly
    # --------------------------
    def find_matching_feature_file(self, agi_id):
        path = os.path.join(self.final_features_dir, f"{agi_id}.fea")
        if os.path.exists(path):
            return f"{agi_id}.fea"
        return None

    def run(self):
        print(f"Loading feature index: {self.feature_index_file}")
        feat_df = pd.read_csv(self.feature_index_file, sep='\t')

        total_tasks = len(feat_df)
        tf_labels = ['UNKNOWN'] * total_tasks
        tf_to_feature_mapping = [-1] * total_tasks
        unique_features = set()
        matched_count = 0

        print("\nMapping DNA tasks to Protein features...")

        # --------------------------
        # First pass: collect matches
        # --------------------------
        for _, row in feat_df.iterrows():
            idx = int(row['Index'])
            full_name = str(row['Feature_Name'])

            agi_id = self.extract_atid(full_name)
            if agi_id is None:
                continue

            feature_file = self.find_matching_feature_file(agi_id)

            if feature_file:
                tf_labels[idx] = full_name
                unique_features.add(feature_file)
                matched_count += 1
            else:
                if matched_count < 2:  # avoid flooding logs
                    print(f"  (!) No .fea found for {agi_id}")

        # --------------------------
        # Build feature index mapping
        # --------------------------
        unique_features_list = sorted(list(unique_features))
        feat_to_id = {name: i for i, name in enumerate(unique_features_list)}

        # --------------------------
        # Second pass: assign mapping
        # --------------------------
        for _, row in feat_df.iterrows():
            idx = int(row['Index'])
            full_name = str(row['Feature_Name'])

            agi_id = self.extract_atid(full_name)
            if agi_id is None:
                continue

            feature_file = self.find_matching_feature_file(agi_id)
            if feature_file:
                tf_to_feature_mapping[idx] = feat_to_id[feature_file]

        print(f"Matched {matched_count}/{total_tasks} TFs. Saving...")

        # --------------------------
        # Copy features to standardized names
        # --------------------------
        for i, source_name in enumerate(unique_features_list):
            shutil.copy2(
                os.path.join(self.final_features_dir, source_name),
                os.path.join(self.tf_features_dir, f"feature_{i:03d}.fea")
            )

        # --------------------------
        # Save mapping JSON
        # --------------------------
        mapping_data = {
            "tf_to_feature_mapping": tf_to_feature_mapping,
            "tf_metadata": {
                "tf_labels": tf_labels,
                "tf_ids": list(range(total_tasks))
            },
            "feature_metadata": {
                "feature_files": [f"feature_{i:03d}.fea" for i in range(len(unique_features_list))],
                "original_names": unique_features_list
            }
        }

        out_json = os.path.join(self.deepsea_data_dir, "tf_to_feature_mapping_exact.json")
        with open(out_json, 'w') as f:
            json.dump(mapping_data, f, indent=2)

        print(f"DONE! Mapping file created at {out_json}")


if __name__ == "__main__":
    ArabidopsisTFFeatureMapper().run()