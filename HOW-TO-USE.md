# Unsloth Modal Fine-tuning - How to Use

This guide explains how to use the `unsloth_modal.py` script to run LLM fine-tuning on Modal infrastructure using Unsloth optimizations.

## Prerequisites

1. **Modal Account**: Sign up at [modal.com](https://modal.com)
2. **Modal CLI**: Install and authenticate
   ```bash
   pip install modal
   modal setup
   ```
3. **Hugging Face Token** (optional, required if pushing to hub)
   - Get it from [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)

## Basic Usage

### Simple Run (Default Settings)

Push trained model to Hugging Face Hub:
```bash
modal run unsloth_modal.py --hf-token "your_hf_token_here"
```

This uses the default configuration:
- Model: `VortexHunter23/LeoPARD-Coder-0.8.2`
- Dataset: `BAAI/TACO`
- 375 training steps
- Batch size: 2
- Pushes to hub: `VortexHunter23/LeoPARD-Coder-0.8.6`
- Does NOT save locally

### Save Model Locally Only

```bash
modal run unsloth_modal.py --save-locally true --push-to-hub false
```

### Save Both Locally and Push to Hub

```bash
modal run unsloth_modal.py --hf-token "your_hf_token_here" --save-locally true
```

## All Available Flags

### Model & Dataset Configuration

| Flag | Default | Type | Description |
|------|---------|------|-------------|
| `--model-name` | `VortexHunter23/LeoPARD-Coder-0.8.2` | string | Hugging Face model ID to fine-tune |
| `--dataset-name` | `BAAI/TACO` | string | Hugging Face dataset ID to train on |
| `--dataset-split` | `train` | string | Dataset split to use (e.g., "train", "train[:10%]") |
| `--max-seq-length` | `2048` | int | Maximum sequence length for tokenization |

### Quantization

| Flag | Default | Type | Description |
|------|---------|------|-------------|
| `--load-in-4bit` | `true` | bool | Use 4-bit quantization (reduces memory) |

### Training Hyperparameters

| Flag | Default | Type | Description |
|------|---------|------|-------------|
| `--per-device-train-batch-size` | `2` | int | Batch size per GPU device |
| `--gradient-accumulation-steps` | `4` | int | Number of gradient accumulation steps |
| `--warmup-steps` | `5` | int | Number of warmup steps |
| `--num-train-epochs` | `1` | int | Number of training epochs |
| `--max-steps` | `375` | int | Maximum number of training steps |
| `--learning-rate` | `2e-4` | float | Learning rate for optimizer |
| `--weight-decay` | `0.01` | float | Weight decay for regularization |

### Checkpointing & Logging

| Flag | Default | Type | Description |
|------|---------|------|-------------|
| `--save-steps` | `350` | int | Save checkpoint every N steps |
| `--output-dir` | `outputs` | string | Local directory name for checkpoints |

### Model Output

| Flag | Default | Type | Description |
|------|---------|------|-------------|
| `--hf-token` | `None` | string | Hugging Face API token (required for hub push) |
| `--save-locally` | `false` | bool | Save final model locally in checkpoints volume |
| `--push-to-hub` | `true` | bool | Push final model to Hugging Face Hub |

## Common Use Cases

### Quick Test Run (1 step)
```bash
modal run unsloth_modal.py --max-steps 1 --save-locally true --push-to-hub false
```

### Fine-tune with Different Model
```bash
modal run unsloth_modal.py \
  --model-name "meta-llama/Llama-2-7b" \
  --hf-token "your_token"
```

### Use Different Dataset
```bash
modal run unsloth_modal.py \
  --dataset-name "mlabonne/FineTome-100k" \
  --hf-token "your_token"
```

### Longer Training Run
```bash
modal run unsloth_modal.py \
  --max-steps 5000 \
  --save-steps 500 \
  --per-device-train-batch-size 4 \
  --gradient-accumulation-steps 2 \
  --hf-token "your_token"
```

### Full Custom Training
```bash
modal run unsloth_modal.py \
  --model-name "meta-llama/Llama-2-7b-hf" \
  --dataset-name "your-dataset/name" \
  --max-steps 10000 \
  --per-device-train-batch-size 8 \
  --learning-rate 1e-4 \
  --warmup-steps 100 \
  --save-steps 1000 \
  --save-locally true \
  --hf-token "your_token"
```

## Understanding the Output

When you run the script, you'll see:
1. **Job startup**: Modal prepares the container and allocates GPU
2. **Model loading**: Downloads or loads cached model
3. **Dataset processing**: Loads and formats the dataset
4. **Training**: Trains the model with progress updates
5. **Saving**: Saves model locally (if enabled) and/or pushes to hub

Example output:
```
Launching training job: outputs
Model: VortexHunter23/LeoPARD-Coder-0.8.2
Dataset: BAAI/TACO
Starting training with model: VortexHunter23/LeoPARD-Coder-0.8.2
Dataset: BAAI/TACO (train)
Loading model...
Setting up LoRA...
Loading and formatting dataset...
Initializing SFTTrainer...
Starting training...
[Training progress...]
Pushing to Hugging Face Hub...
Model pushed to hub: VortexHunter23/LeoPARD-Coder-0.8.6
Training completed!
```

## GPU & Infrastructure

- **GPU Type**: L40S (can be modified in code)
- **Timeout**: 8 hours
- **Retries**: 2 (auto-retry on failure)
- **Volumes**: Persistent storage for models and checkpoints

## Tips & Best Practices

### Memory Optimization
- Use `--load-in-4bit true` (default) to reduce VRAM usage
- Reduce `--per-device-train-batch-size` if OOM errors occur
- Increase `--gradient-accumulation-steps` to compensate

### Training Speed
- Set `--save-steps` higher than `--max-steps` to skip checkpointing during training
- Use larger batch sizes if you have enough VRAM
- Reduce `--max-seq-length` for faster training (if appropriate for your task)

### Debugging
- Start with `--max-steps 1` to test setup without long training
- Use `--save-locally true` to inspect outputs locally
- Check Modal logs: `modal logs <run_id>`

### Caching
- First run downloads model & dataset (slower)
- Subsequent runs reuse cached files (much faster)
- Models cached in: `/model_cache`
- Checkpoints stored in: `/checkpoints`

## Troubleshooting

### "hf_token is required to push to hub"
Add `--hf-token "your_token"` or set `--push-to-hub false`

### Out of Memory Errors
- Reduce `--per-device-train-batch-size` (e.g., 1 or 2)
- Reduce `--max-seq-length`
- Ensure `--load-in-4bit true` is set

### Dataset Not Found
- Check dataset name on [Hugging Face Hub](https://huggingface.co/datasets)
- Ensure you have internet access on Modal
- Some datasets require authentication

### Model Not Found
- Check model name on [Hugging Face Hub](https://huggingface.co/models)
- Private models require authentication token: `--hf-token`

## Next Steps

After training completes:
1. Model automatically saved to: `VortexHunter23/LeoPARD-Coder-0.8.6` (on hub)
2. Inspect checkpoints: `modal volume ls unsloth-checkpoints`
3. Download checkpoints: `modal volume get unsloth-checkpoints /local/path`

## References

- [Unsloth Documentation](https://github.com/unslothai/unsloth)
- [Modal Documentation](https://modal.com/docs)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers)
- [TRL (Transformer Reinforcement Learning)](https://github.com/huggingface/trl)
