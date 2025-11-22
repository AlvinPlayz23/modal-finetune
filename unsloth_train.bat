@echo off
REM Unsloth Training Script - Windows (Batch)
REM This script automates the setup and execution of Unsloth training on Modal

setlocal enabledelayedexpansion

REM Color codes (using Windows 10+ ANSI escape sequences)
set "BLUE=[94m"
set "GREEN=[92m"
set "YELLOW=[93m"
set "RED=[91m"
set "NC=[0m"

REM Default values
set "MODEL_NAME=VortexHunter23/LeoPARD-Coder-0.8.2"
set "DATASET_NAME=BAAI/TACO"
set "DATASET_SPLIT=train"
set "MAX_STEPS=375"
set "BATCH_SIZE=2"
set "LEARNING_RATE=2e-4"
set "SAVE_LOCALLY=false"
set "PUSH_TO_HUB=true"
set "HF_TOKEN="
set "MODAL_TOKEN_ID="
set "MODAL_TOKEN_SECRET="

REM Parse arguments
:parse_args
if "%~1"=="" goto args_done
if "%~1"=="-h" goto show_help
if "%~1"=="--help" goto show_help
if "%~1"=="-m" (set "MODEL_NAME=%~2" & shift & shift & goto parse_args)
if "%~1"=="--model" (set "MODEL_NAME=%~2" & shift & shift & goto parse_args)
if "%~1"=="-d" (set "DATASET_NAME=%~2" & shift & shift & goto parse_args)
if "%~1"=="--dataset" (set "DATASET_NAME=%~2" & shift & shift & goto parse_args)
if "%~1"=="-s" (set "DATASET_SPLIT=%~2" & shift & shift & goto parse_args)
if "%~1"=="--split" (set "DATASET_SPLIT=%~2" & shift & shift & goto parse_args)
if "%~1"=="--max-steps" (set "MAX_STEPS=%~2" & shift & shift & goto parse_args)
if "%~1"=="-b" (set "BATCH_SIZE=%~2" & shift & shift & goto parse_args)
if "%~1"=="--batch-size" (set "BATCH_SIZE=%~2" & shift & shift & goto parse_args)
if "%~1"=="-l" (set "LEARNING_RATE=%~2" & shift & shift & goto parse_args)
if "%~1"=="--learning-rate" (set "LEARNING_RATE=%~2" & shift & shift & goto parse_args)
if "%~1"=="--save-locally" (set "SAVE_LOCALLY=true" & shift & goto parse_args)
if "%~1"=="--no-push" (set "PUSH_TO_HUB=false" & shift & goto parse_args)
if "%~1"=="--hf-token" (set "HF_TOKEN=%~2" & shift & shift & goto parse_args)
if "%~1"=="--modal-id" (set "MODAL_TOKEN_ID=%~2" & shift & shift & goto parse_args)
if "%~1"=="--modal-secret" (set "MODAL_TOKEN_SECRET=%~2" & shift & shift & goto parse_args)
echo Unknown option: %~1
goto show_help

:args_done
REM Check if modal CLI is installed
echo Checking prerequisites...
modal --version >nul 2>&1
if errorlevel 1 (
    echo %YELLOW%Modal CLI not found. Installing...%NC%
    pip install modal
)

REM Setup Modal authentication if credentials provided
if not "%MODAL_TOKEN_ID%"=="" (
    if not "%MODAL_TOKEN_SECRET%"=="" (
        echo Setting up Modal authentication...
        if not exist "%USERPROFILE%\.modal" mkdir "%USERPROFILE%\.modal"
        (echo %MODAL_TOKEN_ID%) > "%USERPROFILE%\.modal\token_id"
        (echo %MODAL_TOKEN_SECRET%) > "%USERPROFILE%\.modal\token_secret"
        echo %GREEN%Modal authentication configured%NC%
    )
)

REM Validate required arguments
if "%PUSH_TO_HUB%"=="true" (
    if "%HF_TOKEN%"=="" (
        echo %RED%Error: --hf-token is required when pushing to hub%NC%
        exit /b 1
    )
)

REM Print configuration
echo.
echo %GREEN%Training Configuration:%NC%
echo   Model: %BLUE%%MODEL_NAME%%NC%
echo   Dataset: %BLUE%%DATASET_NAME%%NC%
echo   Dataset split: %BLUE%%DATASET_SPLIT%%NC%
echo   Max steps: %BLUE%%MAX_STEPS%%NC%
echo   Batch size: %BLUE%%BATCH_SIZE%%NC%
echo   Learning rate: %BLUE%%LEARNING_RATE%%NC%
echo   Save locally: %BLUE%%SAVE_LOCALLY%%NC%
echo   Push to hub: %BLUE%%PUSH_TO_HUB%%NC%
echo.

REM Run training
echo %BLUE%Launching training on Modal...%NC%
modal run unsloth_modal.py ^
    --model-name "%MODEL_NAME%" ^
    --dataset-name "%DATASET_NAME%" ^
    --dataset-split "%DATASET_SPLIT%" ^
    --max-steps "%MAX_STEPS%" ^
    --per-device-train-batch-size "%BATCH_SIZE%" ^
    --learning-rate "%LEARNING_RATE%" ^
    --save-locally "%SAVE_LOCALLY%" ^
    --push-to-hub "%PUSH_TO_HUB%" ^
    --hf-token "%HF_TOKEN%"

if errorlevel 1 (
    echo %RED%Training failed!%NC%
    exit /b 1
)

echo %GREEN%Training completed successfully!%NC%
exit /b 0

:show_help
echo.
echo %BLUE%Unsloth Training Script for Modal%NC%
echo.
echo %GREEN%Usage:%NC%
echo     unsloth_train.bat [OPTIONS]
echo.
echo %GREEN%OPTIONS:%NC%
echo     -m, --model NAME              Model to fine-tune (default: VortexHunter23/LeoPARD-Coder-0.8.2)
echo     -d, --dataset NAME            Dataset to train on (default: BAAI/TACO)
echo     -s, --split SPLIT             Dataset split (default: train)
echo     --max-steps N                 Maximum training steps (default: 375)
echo     -b, --batch-size N            Batch size per device (default: 2)
echo     -l, --learning-rate LR        Learning rate (default: 2e-4)
echo     --save-locally                Save model locally (default: false)
echo     --no-push                     Don't push to hub (default: push)
echo     --hf-token TOKEN              Hugging Face API token (required if pushing to hub)
echo     --modal-id ID                 Modal Token ID
echo     --modal-secret SECRET         Modal Token Secret
echo     -h, --help                    Show this help message
echo.
echo %GREEN%Examples:%NC%
echo     REM Simple training with defaults
echo     unsloth_train.bat --hf-token "your_token"
echo.
echo     REM Custom model and dataset
echo     unsloth_train.bat --model "meta-llama/Llama-2-7b" --dataset "your/dataset" --hf-token "your_token"
echo.
echo     REM Longer training with local save
echo     unsloth_train.bat --max-steps 5000 --save-locally --hf-token "your_token"
echo.
exit /b 0
