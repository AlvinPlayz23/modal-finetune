# Automation Scripts - Setup & Usage Guide

This guide explains how to use the provided bash scripts to automate Unsloth training on Modal with authentication.

## Scripts Included

1. **`unsloth_train.sh`** - Linux/macOS bash script
2. **`unsloth_train.bat`** - Windows batch script

## Prerequisites

### 1. Install Modal CLI
```bash
pip install modal
```

### 2. Get Your Modal Credentials

To get your Modal Token ID and Secret:

1. Go to [modal.com](https://modal.com)
2. Log in to your account
3. Go to Settings → Tokens → API Tokens
4. Create a new token (if you don't have one)
5. Copy your **Token ID** and **Token Secret**

### 3. Get Hugging Face Token (Optional)

Required only if you want to push models to Hugging Face Hub:

1. Go to [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
2. Create a **Write** access token
3. Copy the token

## Linux/macOS Setup

### Make script executable
```bash
chmod +x unsloth_train.sh
```

### Basic usage
```bash
./unsloth_train.sh --hf-token "your_hf_token"
```

### With Modal credentials
```bash
./unsloth_train.sh \
    --modal-id "your_modal_token_id" \
    --modal-secret "your_modal_token_secret" \
    --hf-token "your_hf_token"
```

### Common examples
```bash
# Default training (375 steps)
./unsloth_train.sh --hf-token "hf_xxx"

# Custom model
./unsloth_train.sh \
    --model "meta-llama/Llama-2-7b" \
    --hf-token "hf_xxx"

# Longer training
./unsloth_train.sh \
    --max-steps 5000 \
    --batch-size 4 \
    --hf-token "hf_xxx"

# Save locally AND push to hub
./unsloth_train.sh \
    --save-locally \
    --hf-token "hf_xxx"

# Only save locally (no hub push)
./unsloth_train.sh --no-push --save-locally

# With all options
./unsloth_train.sh \
    --modal-id "your_id" \
    --modal-secret "your_secret" \
    --model "VortexHunter23/LeoPARD-Coder-0.8.2" \
    --dataset "BAAI/TACO" \
    --max-steps 5000 \
    --batch-size 4 \
    --learning-rate "1e-4" \
    --save-locally \
    --hf-token "hf_xxx"
```

### View help
```bash
./unsloth_train.sh --help
```

## Windows Setup

### Basic usage
```cmd
unsloth_train.bat --hf-token "your_hf_token"
```

### With Modal credentials
```cmd
unsloth_train.bat ^
    --modal-id "your_modal_token_id" ^
    --modal-secret "your_modal_token_secret" ^
    --hf-token "your_hf_token"
```

### Common examples
```cmd
REM Default training
unsloth_train.bat --hf-token "hf_xxx"

REM Custom model
unsloth_train.bat --model "meta-llama/Llama-2-7b" --hf-token "hf_xxx"

REM Longer training
unsloth_train.bat --max-steps 5000 --batch-size 4 --hf-token "hf_xxx"

REM Save locally and push
unsloth_train.bat --save-locally --hf-token "hf_xxx"

REM Only save locally
unsloth_train.bat --no-push --save-locally
```

### View help
```cmd
unsloth_train.bat --help
```

## All Available Flags

| Flag | Value | Description |
|------|-------|-------------|
| `-m, --model NAME` | string | Hugging Face model ID (default: VortexHunter23/LeoPARD-Coder-0.8.2) |
| `-d, --dataset NAME` | string | Hugging Face dataset ID (default: BAAI/TACO) |
| `-s, --split SPLIT` | string | Dataset split (default: train) |
| `--max-steps N` | int | Training steps (default: 375) |
| `-b, --batch-size N` | int | Batch size per device (default: 2) |
| `-l, --learning-rate LR` | float | Learning rate (default: 2e-4) |
| `--save-locally` | flag | Save model locally |
| `--no-push` | flag | Don't push to Hugging Face Hub |
| `--hf-token TOKEN` | string | Hugging Face API token |
| `--modal-id ID` | string | Modal Token ID |
| `--modal-secret SECRET` | string | Modal Token Secret |
| `-h, --help` | flag | Show help message |

## Advanced: Store Credentials in Environment Variables

Instead of passing tokens every time, you can store them as environment variables:

### Linux/macOS
```bash
export HF_TOKEN="your_hf_token"
export MODAL_TOKEN_ID="your_modal_id"
export MODAL_TOKEN_SECRET="your_modal_secret"

# Then just run:
./unsloth_train.sh
```

Or add to `~/.bashrc` or `~/.zshrc`:
```bash
export HF_TOKEN="your_hf_token"
export MODAL_TOKEN_ID="your_modal_id"
export MODAL_TOKEN_SECRET="your_modal_secret"
```

### Windows
```cmd
setx HF_TOKEN "your_hf_token"
setx MODAL_TOKEN_ID "your_modal_id"
setx MODAL_TOKEN_SECRET "your_modal_secret"

REM Then just run:
unsloth_train.bat
```

## Automation with Cron (Linux/macOS)

Schedule training to run automatically:

### Edit crontab
```bash
crontab -e
```

### Add a job (runs daily at 2 AM)
```cron
0 2 * * * /path/to/unsloth_train.sh --hf-token "$HF_TOKEN" --max-steps 5000
```

### Add a job (runs every Sunday)
```cron
0 0 * * 0 /path/to/unsloth_train.sh --hf-token "$HF_TOKEN"
```

## Automation with Task Scheduler (Windows)

### Create scheduled task
1. Open Task Scheduler
2. Create Basic Task
3. Set trigger (daily, weekly, etc.)
4. Set action:
   - Program: `cmd.exe`
   - Arguments: `/c "C:\path\to\unsloth_train.bat --hf-token your_token"`

## Troubleshooting

### "Modal CLI not found"
```bash
pip install modal
```

### "Error: --hf-token is required when pushing to hub"
Add `--hf-token "your_token"` or use `--no-push` flag

### Modal authentication failed
Verify your Modal Token ID and Secret are correct:
```bash
./unsloth_train.sh --modal-id "correct_id" --modal-secret "correct_secret"
```

### Out of Memory
Reduce batch size:
```bash
./unsloth_train.sh --batch-size 1 --hf-token "your_token"
```

## Example: Complete Automated Workflow

### Linux/macOS
```bash
#!/bin/bash
export HF_TOKEN="hf_xxxxxxxxxxxx"
export MODAL_TOKEN_ID="xxx"
export MODAL_TOKEN_SECRET="xxx"

/path/to/unsloth_train.sh \
    --max-steps 10000 \
    --batch-size 4 \
    --learning-rate "1e-4" \
    --save-locally
```

### Windows
```cmd
@echo off
set HF_TOKEN=hf_xxxxxxxxxxxx
set MODAL_TOKEN_ID=xxx
set MODAL_TOKEN_SECRET=xxx

call C:\path\to\unsloth_train.bat ^
    --max-steps 10000 ^
    --batch-size 4 ^
    --learning-rate "1e-4" ^
    --save-locally
```

## Next Steps

1. Set up your credentials
2. Run a test training: `./unsloth_train.sh --max-steps 1 --hf-token "your_token"`
3. Monitor the training in Modal dashboard
4. Once comfortable, set up scheduled runs

For more help:
```bash
./unsloth_train.sh --help
```
