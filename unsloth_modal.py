"""
Modal wrapper for unsloth-sft.py fine-tuning script.
Adapts the standalone unsloth-sft.py to run on Modal infrastructure.
"""

import modal
from datetime import datetime
from typing import Optional

# Create Modal app
app = modal.App("unsloth-sft-finetuning")

# Build container image with all dependencies
train_image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install(
        "accelerate==1.9.0",
        "datasets==3.6.0",
        "hf-transfer==0.1.9",
        "huggingface_hub==0.34.2",
        "peft==0.16.0",
        "torch==2.7.0",
        "transformers==4.54.0",
        "trl==0.19.1",
        "unsloth[cu128-torch270]==2025.7.8",
        "unsloth_zoo==2025.7.10",
    )
    .env({"HF_HOME": "/model_cache"})
)

with train_image.imports():
    import unsloth
    import torch
    from trl import SFTTrainer
    from transformers import TrainingArguments
    from unsloth import FastLanguageModel, is_bfloat16_supported
    from datasets import load_dataset

# Volume configuration for caching models and checkpoints
model_cache_volume = modal.Volume.from_name(
    "unsloth-model-cache", create_if_missing=True
)
checkpoint_volume = modal.Volume.from_name(
    "unsloth-checkpoints", create_if_missing=True
)

GPU_TYPE = "L40S"
TIMEOUT_HOURS = 8


@app.function(
    image=train_image,
    gpu=GPU_TYPE,
    volumes={
        "/model_cache": model_cache_volume,
        "/checkpoints": checkpoint_volume,
    },
    timeout=TIMEOUT_HOURS * 60 * 60,
    retries=modal.Retries(initial_delay=0.0, max_retries=2),
)
def run_unsloth_training(
    model_name: str,
    dataset_name: str,
    dataset_split: str,
    max_seq_length: int,
    load_in_4bit: bool,
    per_device_train_batch_size: int,
    gradient_accumulation_steps: int,
    warmup_steps: int,
    num_train_epochs: int,
    max_steps: int,
    learning_rate: float,
    output_dir: str,
    save_steps: int,
    hf_token: Optional[str] = None,
    save_locally: bool = False,
    push_to_hub: bool = True,
):
    """Run unsloth SFT training with specified configuration."""

    # Setup paths
    checkpoint_path = f"/checkpoints/{output_dir}"

    print(f"Starting training with model: {model_name}")
    print(f"Dataset: {dataset_name} ({dataset_split})")

    # Load model
    print("Loading model...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=max_seq_length,
        dtype=None,
        load_in_4bit=load_in_4bit,
    )

    # Setup LoRA
    print("Setting up LoRA...")
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=3407,
        use_rslora=False,
        loftq_config=None,
    )

    # Format dataset
    print("Loading and formatting dataset...")
    alpaca_prompt = """
### Input:
{}

### Response:
{}"""

    EOS_TOKEN = tokenizer.eos_token

    def formatting_prompts_func(examples):
        inputs = examples["question"] if "question" in examples else examples.get("prompt", [])
        outputs = examples["solutions"] if "solutions" in examples else examples.get("response", [])
        texts = []
        for input, output in zip(inputs, outputs):
            text = alpaca_prompt.format(input, output) + EOS_TOKEN
            texts.append(text)
        return {"text": texts}

    # Load dataset
    dataset = load_dataset(dataset_name, split=dataset_split, trust_remote_code=True)
    dataset = dataset.map(formatting_prompts_func, batched=True)

    # Setup trainer
    print("Initializing SFTTrainer...")
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=max_seq_length,
        dataset_num_proc=2,
        packing=False,
        args=TrainingArguments(
            per_device_train_batch_size=per_device_train_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            warmup_steps=warmup_steps,
            num_train_epochs=num_train_epochs,
            max_steps=max_steps,
            learning_rate=learning_rate,
            fp16=not is_bfloat16_supported(),
            bf16=is_bfloat16_supported(),
            logging_steps=1,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="linear",
            seed=3407,
            output_dir=checkpoint_path,
            save_strategy="steps",
            save_steps=save_steps,
            report_to="none",
        ),
    )

    # Train
    print("Starting training...")
    trainer_stats = trainer.train()

    # Save locally if enabled
    if save_locally:
        print("Saving model locally...")
        model.save_pretrained(f"{checkpoint_path}/final_model")
        tokenizer.save_pretrained(f"{checkpoint_path}/final_model")
        print(f"Model saved to: {checkpoint_path}/final_model")

    # Push to hub if enabled
    if push_to_hub:
        if not hf_token:
            raise ValueError("hf_token is required to push to hub")
        print("Pushing to Hugging Face Hub...")
        model.push_to_hub("VortexHunter23/LeoPARD-Coder-0.8.6", token=hf_token)
        tokenizer.push_to_hub("VortexHunter23/LeoPARD-Coder-0.8.6", token=hf_token)
        print("Model pushed to hub: VortexHunter23/LeoPARD-Coder-0.8.6")

    print("Training completed!")
    return trainer_stats


@app.local_entrypoint()
def main(
    model_name: str = "VortexHunter23/LeoPARD-Coder-0.8.2",
    dataset_name: str = "BAAI/TACO",
    dataset_split: str = "train",
    max_seq_length: int = 2048,
    load_in_4bit: bool = True,
    per_device_train_batch_size: int = 2,
    gradient_accumulation_steps: int = 4,
    warmup_steps: int = 5,
    num_train_epochs: int = 1,
    max_steps: int = 375,
    learning_rate: float = 2e-4,
    output_dir: str = "outputs",
    save_steps: int = 350,
    hf_token: Optional[str] = None,
    save_locally: bool = False,
    push_to_hub: bool = True,
):
    """
    Launch unsloth SFT training on Modal.

    Example usage:
        modal run unsloth_modal.py --model-name "meta-llama/Llama-2-7b"
    """
    print(f"Launching training job: {output_dir}")
    print(f"Model: {model_name}")
    print(f"Dataset: {dataset_name}")

    result = run_unsloth_training.remote(
        model_name=model_name,
        dataset_name=dataset_name,
        dataset_split=dataset_split,
        max_seq_length=max_seq_length,
        load_in_4bit=load_in_4bit,
        per_device_train_batch_size=per_device_train_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        warmup_steps=warmup_steps,
        num_train_epochs=num_train_epochs,
        max_steps=max_steps,
        learning_rate=learning_rate,
        output_dir=output_dir,
        save_steps=save_steps,
        hf_token=hf_token,
        save_locally=save_locally,
        push_to_hub=push_to_hub,
    )

    print("Training job completed successfully!")
    return result
