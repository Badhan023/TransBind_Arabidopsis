#!/bin/bash

#MODEL_DIR=$1
#INPUT_DIR=$2
#OUTPUT_DIR=$3
#DEVICE=${4:-cuda:0}

MODEL_DIR="/scratch/bd2866/TransBind_Arabidopsis/ESM-DBP"
INPUT_DIR="/scratch/bd2866/TransBind_GreenTF/data/tf_fastas"
OUTPUT_DIR="/scratch/bd2866/TransBind_GreenTF/data/predictions"
DEVICE="cuda:0"

if [ -z "$MODEL_DIR" ] || [ -z "$INPUT_DIR" ] || [ -z "$OUTPUT_DIR" ]; then
    echo "Usage: $0 <MODEL_DIR> <TF_FASTA_DIR> <OUTPUT_DIR> [DEVICE]"
    exit 1
fi

mkdir -p "$OUTPUT_DIR"

echo "===== ARABIDOPSIS TRANSBIND PREDICTION ====="
echo "Model: $MODEL_DIR"
echo "Input FASTA dir: $INPUT_DIR"
echo "Output dir: $OUTPUT_DIR"
echo "Device: $DEVICE"

count=0
total=$(ls "$INPUT_DIR"/*.fasta | wc -l)

for fasta_file in "$INPUT_DIR"/*.fasta; do

    TF_NAME=$(basename "$fasta_file" .fasta)
    OUTPUT_FILE="${OUTPUT_DIR}/${TF_NAME}_prediction.res"

    #  Skip if already done 
    if [ -f "$OUTPUT_FILE" ]; then
        echo "[SKIP] $TF_NAME already processed"
        continue
    fi

    echo "[RUN] ($count/$total) Processing $TF_NAME"

    CUDA_VISIBLE_DEVICES=0 python prediction.py \
        "$MODEL_DIR" \
        "$fasta_file" \
        "$OUTPUT_DIR" \
        "$DEVICE"

    if [ $? -ne 0 ]; then
        echo "[ERROR] Failed for $TF_NAME"
        continue
    fi

    # Rename output safely
    if [ -f "${OUTPUT_DIR}/DBP_TF_prediction.res" ]; then
        mv "${OUTPUT_DIR}/DBP_TF_prediction.res" "$OUTPUT_FILE"
    else
        echo "[WARNING] Output missing for $TF_NAME"
    fi

    ((count++))
done

echo "===== ALL TFs COMPLETED ====="