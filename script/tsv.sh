#!/bin/bash
# Stop execution if any command fails
set -e

# Change directory to the project root
cd "$(dirname "$0")/.."

# Configuration variables
# LLM options: Llama-3.1-8B-Instruct, Llama-3.1-70B-Instruct, Qwen2.5-32B-Instruct, Mistral-7B-Instruct-v0.3
LLM="Llama-3.1-8B-Instruct"

# LLM_FAMILY options: Llama3_1, Qwen2_5, Mistral
LLM_FAMILY="Llama3_1"
DEVICES="0,1,2,3"   # Devices for feature extraction (multi-GPU supported)
DEVICE=0            # Device for training/testing (single-GPU)
BATCH_SIZE=128
SEED=43

echo "==========================================================="
echo "Pipeline for TSV (LLM: $LLM)"
echo "==========================================================="

# ---------------------------------------------------------
# Step 1: TSV Parameter Training
# ---------------------------------------------------------
echo -e "\n>>> [Step 1/7] TSV Parameter Training (for all benchmarks and roles)..."

case "$LLM" in
    "Llama-3.1-8B-Instruct")
        MODEL_NAME="llama3.1-8B"
        STR_LAYER=8
        ;;
    "Llama-3.1-70B-Instruct")
        MODEL_NAME="llama3.1-70B"
        STR_LAYER=40
        ;;
    "Qwen2.5-32B-Instruct")
        MODEL_NAME="qwen2.5-32B"
        STR_LAYER=16
        ;;
    "Mistral-7B-Instruct-v0.3")
        MODEL_NAME="mistral-7B"
        STR_LAYER=16
        ;;
    *)
        echo "Unknown LLM: $LLM"
        exit 1
        ;;
esac

for bench in trivia_qa nq_open halueval mmlu; do
    for role in R E; do
        echo "  -> Training TSV for bench: $bench, role: $role, layer: $STR_LAYER"
        python feature/tsv/TSV_Train.py \
            --llm_family "$LLM_FAMILY" \
            --llm "$LLM" \
            --model_name "$MODEL_NAME" \
            --str_layer "$STR_LAYER" \
            --bench "$bench" \
            --role "$role" \
            --devices "$DEVICES"
    done
done

# ---------------------------------------------------------
# Step 2: Feature Extraction
# ---------------------------------------------------------
echo -e "\n>>> [Step 2/7] Feature Extraction..."
python feature/tsv/extraction.py \
    --llm_family "$LLM_FAMILY" \
    --llm "$LLM" \
    --devices "$DEVICES"

# ---------------------------------------------------------
# Step 3: Base Train (Baseline classification)
# ---------------------------------------------------------
echo -e "\n>>> [Step 3/7] Base Train: Baseline classification..."
(cd classification/Base-Train && python tsv.py \
    --llm "$LLM" \
    --device "$DEVICE" \
    --batch_size "$BATCH_SIZE" \
    --seed "$SEED")

# ---------------------------------------------------------
# Step 4: Base Test
# ---------------------------------------------------------
echo -e "\n>>> [Step 4/7] Base Test..."
(cd classification/Base-Test && python tsv.py \
    --llm "$LLM" \
    --device "$DEVICE" \
    --batch_size "$BATCH_SIZE" \
    --seed "$SEED")

# ---------------------------------------------------------
# Step 5: LaaB Train (Stage-1: Mutual Training)
# ---------------------------------------------------------
echo -e "\n>>> [Step 5/7] LaaB Stage-1 Train..."
(cd classification/LaaB-Train && python tsv_S1.py \
    --llm "$LLM" \
    --device "$DEVICE" \
    --batch_size "$BATCH_SIZE" \
    --seed "$SEED")

# ---------------------------------------------------------
# Step 6: LaaB Train (Stage-2: Joint Fine-tuning)
# ---------------------------------------------------------
echo -e "\n>>> [Step 6/7] LaaB Stage-2 Train..."
(cd classification/LaaB-Train && python tsv_S2.py \
    --llm "$LLM" \
    --device "$DEVICE" \
    --batch_size "$BATCH_SIZE" \
    --lr 1e-6 \
    --seed "$SEED")

# ---------------------------------------------------------
# Step 7: LaaB Test
# ---------------------------------------------------------
echo -e "\n>>> [Step 7/7] LaaB Stage-2 Test..."
(cd classification/LaaB-Test && python tsv.py \
    --llm "$LLM" \
    --device "$DEVICE" \
    --batch_size "$BATCH_SIZE" \
    --lr 1e-6 \
    --seed "$SEED")

echo -e "\n==========================================================="
echo "TSV Pipeline Completed Successfully!"
echo "==========================================================="
