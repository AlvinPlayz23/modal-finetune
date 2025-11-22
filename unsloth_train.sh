#!/bin/bash

# Unsloth Training Script - Linux/macOS
# This script automates the setup and execution of Unsloth training on Modal

set -e

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Default values
MODEL_NAME="VortexHunter23/LeoPARD-Coder-0.8.2"
DATASET_NAME="BAAI/TACO"
DATASET_SPLIT="train"
MAX_STEPS=375
BATCH_SIZE=2
LEARNING_RATE="2e-4"
SAVE_LOCALLY="false"
PUSH_TO_HUB="true"
HF_TOKEN=""
MODAL_TOKEN_ID=""
MODAL_TOKEN_SECRET=""

# Help function
show_help() {
    cat << EOF
${BLUE}Unsloth Training Script for Modal${NC}

${GREEN}Usage:${NC}
    ./unsloth_train.sh [OPTIONS]

${GREEN}OPTIONS:${NC}
    -m, --model NAME              Model to fine-tune (default: VortexHunter23/LeoPARD-Coder-0.8.2)
    -d, --dataset NAME            Dataset to train on (default: BAAI/TACO)
    -s, --split SPLIT             Dataset split (default: train)
    --max-steps N                 Maximum training steps (default: 375)
    -b, --batch-size N            Batch size per device (default: 2)
    -l, --learning-rate LR        Learning rate (default: 2e-4)
    --save-locally                Save model locally (default: false)
    --no-push                     Don't push to hub (default: push)
    --hf-token TOKEN              Hugging Face API token (required if pushing to hub)
    --modal-id ID                 Modal Token ID
    --modal-secret SECRET         Modal Token Secret
    -h, --help                    Show this help message

${GREEN}Examples:${NC}
    # Simple training with defaults
    ./unsloth_train.sh --hf-token "your_token"

    # Custom model and dataset
    ./unsloth_train.sh --model "meta-llama/Llama-2-7b" --dataset "your/dataset" --hf-token "your_token"

    # Longer training with local save
    ./unsloth_train.sh --max-steps 5000 --save-locally --hf-token "your_token"

    # With Modal authentication
    ./unsloth_train.sh --modal-id "your_id" --modal-secret "your_secret" --hf-token "your_token"

EOF
}

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        -m|--model)
            MODEL_NAME="$2"
            shift 2
            ;;
        -d|--dataset)
            DATASET_NAME="$2"
            shift 2
            ;;
        -s|--split)
            DATASET_SPLIT="$2"
            shift 2
            ;;
        --max-steps)
            MAX_STEPS="$2"
            shift 2
            ;;
        -b|--batch-size)
            BATCH_SIZE="$2"
            shift 2
            ;;
        -l|--learning-rate)
            LEARNING_RATE="$2"
            shift 2
            ;;
        --save-locally)
            SAVE_LOCALLY="true"
            shift
            ;;
        --no-push)
            PUSH_TO_HUB="false"
            shift
            ;;
        --hf-token)
            HF_TOKEN="$2"
            shift 2
            ;;
        --modal-id)
            MODAL_TOKEN_ID="$2"
            shift 2
            ;;
        --modal-secret)
            MODAL_TOKEN_SECRET="$2"
            shift 2
            ;;
        -h|--help)
            show_help
            exit 0
            ;;
        *)
            echo -e "${RED}Unknown option: $1${NC}"
            show_help
            exit 1
            ;;
    esac
done

# Check if modal CLI is installed
echo -e "${BLUE}Checking prerequisites...${NC}"
if ! command -v modal &> /dev/null; then
    echo -e "${YELLOW}Modal CLI not found. Installing...${NC}"
    pip install modal
fi

# Setup Modal authentication if credentials provided
if [ -n "$MODAL_TOKEN_ID" ] && [ -n "$MODAL_TOKEN_SECRET" ]; then
    echo -e "${BLUE}Setting up Modal authentication...${NC}"
    mkdir -p ~/.modal
    echo "$MODAL_TOKEN_ID" > ~/.modal/token_id
    echo "$MODAL_TOKEN_SECRET" > ~/.modal/token_secret
    chmod 600 ~/.modal/token_id ~/.modal/token_secret
    echo -e "${GREEN}✓ Modal authentication configured${NC}"
fi

# Validate required arguments
if [ "$PUSH_TO_HUB" = "true" ] && [ -z "$HF_TOKEN" ]; then
    echo -e "${RED}Error: --hf-token is required when pushing to hub${NC}"
    exit 1
fi

# Print configuration
echo -e "${GREEN}Training Configuration:${NC}"
echo -e "  Model: ${BLUE}$MODEL_NAME${NC}"
echo -e "  Dataset: ${BLUE}$DATASET_NAME${NC}"
echo -e "  Dataset split: ${BLUE}$DATASET_SPLIT${NC}"
echo -e "  Max steps: ${BLUE}$MAX_STEPS${NC}"
echo -e "  Batch size: ${BLUE}$BATCH_SIZE${NC}"
echo -e "  Learning rate: ${BLUE}$LEARNING_RATE${NC}"
echo -e "  Save locally: ${BLUE}$SAVE_LOCALLY${NC}"
echo -e "  Push to hub: ${BLUE}$PUSH_TO_HUB${NC}"
echo ""

# Run training
echo -e "${BLUE}Launching training on Modal...${NC}"
modal run unsloth_modal.py \
    --model-name "$MODEL_NAME" \
    --dataset-name "$DATASET_NAME" \
    --dataset-split "$DATASET_SPLIT" \
    --max-steps "$MAX_STEPS" \
    --per-device-train-batch-size "$BATCH_SIZE" \
    --learning-rate "$LEARNING_RATE" \
    --save-locally "$SAVE_LOCALLY" \
    --push-to-hub "$PUSH_TO_HUB" \
    --hf-token "$HF_TOKEN"

echo -e "${GREEN}✓ Training completed successfully!${NC}"
