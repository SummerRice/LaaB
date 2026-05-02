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
echo "Pipeline for SAPLMA (LLM: $LLM)"
echo "==========================================================="

# ---------------------------------------------------------
# Step 1: Feature Extraction
# ---------------------------------------------------------
echo -e "\n>>> [Step 1/7] Feature Extraction..."
python feature/saplma/extraction.py \
    --llm_family "$LLM_FAMILY" \
    --llm "$LLM" \
    --devices "$DEVICES"

# ---------------------------------------------------------
# Step 2: Base Train (Best Layer Selection - Kval)
# ---------------------------------------------------------
echo -e "\n>>> [Step 2/7] Base Train: Selecting best layer (Kval)..."
(cd classification/Base-Train && python saplma_kval.py \
    --llm "$LLM" \
    --device "$DEVICE" \
    --batch_size "$BATCH_SIZE" \
    --seed "$SEED")

# ---------------------------------------------------------
# Step 3: Base Train (Normal Baseline)
# ---------------------------------------------------------
echo -e "\n>>> [Step 3/7] Base Train: Baseline classification..."
(cd classification/Base-Train && python saplma.py \
    --llm "$LLM" \
    --device "$DEVICE" \
    --batch_size "$BATCH_SIZE" \
    --seed "$SEED")

# ---------------------------------------------------------
# Step 4: Base Test
# ---------------------------------------------------------
echo -e "\n>>> [Step 4/7] Base Test..."
(cd classification/Base-Test && python saplma.py \
    --llm "$LLM" \
    --device "$DEVICE" \
    --batch_size "$BATCH_SIZE" \
    --seed "$SEED")

# ---------------------------------------------------------
# Step 5: LaaB Train (Stage-1: Mutual Training)
# ---------------------------------------------------------
echo -e "\n>>> [Step 5/7] LaaB Stage-1 Train..."
(cd classification/LaaB-Train && python saplma_S1.py \
    --llm "$LLM" \
    --device "$DEVICE" \
    --batch_size "$BATCH_SIZE" \
    --seed "$SEED")

# ---------------------------------------------------------
# Step 6: LaaB Train (Stage-2: Joint Fine-tuning)
# ---------------------------------------------------------
echo -e "\n>>> [Step 6/7] LaaB Stage-2 Train..."
(cd classification/LaaB-Train && python saplma_S2.py \
    --llm "$LLM" \
    --device "$DEVICE" \
    --batch_size "$BATCH_SIZE" \
    --lr 1e-6 \
    --seed "$SEED")

# ---------------------------------------------------------
# Step 7: LaaB Test
# ---------------------------------------------------------
echo -e "\n>>> [Step 7/7] LaaB Stage-2 Test..."
(cd classification/LaaB-Test && python saplma.py \
    --llm "$LLM" \
    --device "$DEVICE" \
    --batch_size "$BATCH_SIZE" \
    --lr 1e-6 \
    --seed "$SEED")

echo -e "\n==========================================================="
echo "SAPLMA Pipeline Completed Successfully!"
echo "==========================================================="
