import pandas as pd

df = pd.read_csv("/scratch/bd2866/GreenTF_dataset/matrix_filtered_201_241.tsv", sep="\t")

bed = []
for r in df["region"]:
    chrom, start, end, peak = r.split("_")
    bed.append([f"chr{chrom}", int(start), int(end), r])

bed_df = pd.DataFrame(bed, columns=["chr", "start", "end", "name"])
bed_df.to_csv("/scratch/bd2866/GreenTF_dataset/GreenTF_bins.bed", sep="\t", header=False, index=False)