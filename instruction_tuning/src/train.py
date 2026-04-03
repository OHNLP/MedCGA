"""
Instruction Tuning Training Script
Fine-tunes Qwen2-7B-Instruct on clinical sentence classification using LoRA (SFTTrainer).
"""

import gc
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pandas as pd
import torch
from datasets import Dataset
from dotenv import load_dotenv
from peft import LoraConfig
from sklearn.model_selection import train_test_split
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from trl import SFTTrainer

warnings.filterwarnings("ignore")
load_dotenv()
torch.manual_seed(42)

PROJECT_ROOT = Path(__file__).parent.parent.parent

MODEL_NAME = "Qwen/Qwen2-7B-Instruct"
RUN_NAME = "qwen2_7b_instruct_aging_llm"
EXCLUDED_NORMS = ["medication"]


# --- Configuration ---
@dataclass
class ScriptArguments:
    """
    Configuration for instruction tuning
    """

    local_rank: Optional[int] = field(
        default=-1, metadata={"help": "Used for multi-gpu"}
    )

    # Training hyperparameters (keeping proven values)
    per_device_train_batch_size: Optional[int] = field(default=8)
    per_device_eval_batch_size: Optional[int] = field(default=8)
    gradient_accumulation_steps: Optional[int] = field(default=17)
    learning_rate: Optional[float] = field(default=1e-4)
    max_grad_norm: Optional[float] = field(default=0.3)
    weight_decay: Optional[int] = field(default=0.01)
    lora_alpha: Optional[int] = field(default=256)
    lora_dropout: Optional[float] = field(default=0.0)
    lora_r: Optional[int] = field(default=128)
    max_seq_length: Optional[int] = field(default=2560)
    model_name: Optional[str] = field(
        default=MODEL_NAME,
        metadata={"help": "The model for instruction tuning"},
    )

    use_4bit: Optional[bool] = field(
        default=False,
        metadata={"help": "Activate 4bit precision base model loading"},
    )
    use_nested_quant: Optional[bool] = field(
        default=False,
        metadata={"help": "Activate nested quantization for 4bit base models"},
    )
    bnb_4bit_compute_dtype: Optional[str] = field(
        default="float16",
        metadata={"help": "Compute dtype for 4bit base models"},
    )
    bnb_4bit_quant_type: Optional[str] = field(
        default="nf4",
        metadata={"help": "Quantization type fp4 or nf4"},
    )
    num_train_epochs: Optional[int] = field(
        default=1,
        metadata={"help": "The number of training epochs for the reward model."},
    )
    fp16: Optional[bool] = field(
        default=False,
        metadata={"help": "Enables fp16 training."},
    )
    bf16: Optional[bool] = field(
        default=True,
        metadata={"help": "Enables bf16 training."},
    )
    packing: Optional[bool] = field(
        default=False,
        metadata={"help": "Use packing dataset creating."},
    )
    gradient_checkpointing: Optional[bool] = field(
        default=False,
        metadata={"help": "Enables gradient checkpointing."},
    )
    optim: Optional[str] = field(
        default="adamw_torch",
        metadata={"help": "The optimizer to use."},
    )
    lr_scheduler_type: str = field(
        # default="cosine_with_warmup",
        default="cosine",
        metadata={
            "help": "Learning rate schedule. Constant a bit better than cosine, and has advantage for analysis"
        },
    )
    max_steps: int = field(
        default=10000000000,
        metadata={"help": "How many optimizer update steps to take"},
    )
    warmup_steps: int = field(
        default=100, metadata={"help": "# of steps to do a warmup for"}
    )
    group_by_length: bool = field(
        default=True,
        metadata={
            "help": "Group sequences into batches with same length. Saves memory and speeds up training considerably."
        },
    )
    save_steps: int = field(
        default=1000, metadata={"help": "Save checkpoint every X updates steps."}
    )
    logging_steps: int = field(
        default=100, metadata={"help": "Log every X updates steps."}
    )
    merge_and_push: Optional[bool] = field(
        default=False,
        metadata={"help": "Merge and push weights after training"},
    )
    # Output directory for instruction tuning
    output_dir: str = field(
        default=project_root / f"models/{MODEL_NAME.split('/')[-1]}_aging_llm",
        metadata={"help": "Output directory for instruction tuning model"},
    )
    resume_from_checkpoint: Optional[str] = field(
        default=None,
        metadata={
            "help": "Resume training from this checkpoint (relative to output_dir). Set to None to start fresh training."
        },
    )


# --- Data ---

def load_data(data_path: Path) -> pd.DataFrame:
    """Load and preprocess the instruction set CSV."""
    df = pd.read_csv(data_path, encoding="latin-1")
    df = df[~df["norm"].isin(EXCLUDED_NORMS)]

    print(f"Data shape before cleaning: {df.shape}")
    print(f"Missing values in 'norm': {df['norm'].isna().sum()}")
    df["norm"] = df["norm"].fillna("None")

    if "label" in df.columns:
        df.loc[df["label"] == 2, "label"] = 0
        df["assigned_norm"] = df.apply(
            lambda row: row["norm"] if row["label"] == 1 else "None", axis=1
        )
        df.drop(columns=["norm", "label"], inplace=True)
        df.rename(columns={"assigned_norm": "norm"}, inplace=True)

    print(f"Loaded {len(df)} samples | {df['norm'].nunique()} unique categories")
    print(df["norm"].value_counts().head(10))
    return df


# Initialize
script_args = ScriptArguments()

data_path = PROJECT_ROOT / "data/training/instruction_set.csv"
print("Loading clinical data...")
data_df = load_data(data_path)

print("\nCreating train/validation splits...")
train_df, val_df = train_test_split(
    data_df, test_size=0.2, stratify=data_df["norm"], random_state=42
)
train_df = train_df.reset_index(drop=True)
val_df = val_df.reset_index(drop=True)
print(f"Train: {len(train_df)} | Val: {len(val_df)}")

# --- Prompts ---

def load_prompts() -> tuple[str, str]:
    """Load training (short) and full in-context prompts."""
    prompt_path = Path(__file__).parent / "prompts/incontext_prompt.txt"
    with open(prompt_path) as f:
        full_prompt = f.read()

    training_prompt = (
        "You are a clinical NLP expert. Your task is to classify each clinical sentence into exactly "
        "one category from a predefined list, based on the Comprehensive Geriatric Assessment and "
        "Age-Friendly Health System evaluation framework.\n"
        "Each sentence must be assigned one and only one category.\n"
        "If no category clearly applies, return none.\n\n"
        "Output the category name only as a plain string (e.g., delirium or none).\n"
        "Do not return multiple labels, brackets, or explanations.\n"
        "Do not create new categories or rephrase existing ones. Only use categories from the list below.\n\n"
        'For each sentence, generate one of the following categories: "agitation", "ams", "basic_adl", '
        '"bathing", "cognitive_impairment", "confusion", "continence", "delirium", "depression", '
        '"disconnected", "disorganized_thinking", "disoriented", "doing_laundry", "dressing", '
        '"encephalopathy", "falls", "feeding", "financial_strain", "fluctuation", "food_insecurity", '
        '"goal_of_care", "handing_finance", "handyman_work", "hallucination", "hospice", "housekeeping", '
        '"housing_insecurity", "inattention", "limitation_of_lst", "managing_medication", "palliative_care", '
        '"physical_activity", "preparing_food", "reoriented", "shopping", "social_family_support", '
        '"telephone_use", "toileting", "transferring", "transportation_barrier", "using_transportation", "None"'
    )
    return training_prompt, full_prompt


TRAINING_PROMPT, FULL_PROMPT = load_prompts()
print(f"Training prompt: {len(TRAINING_PROMPT)} chars | Full prompt: {len(FULL_PROMPT)} chars")


# --- Dataset Generators ---

def gen_batches_train():
    """Yield chat-formatted training examples."""
    for _, row in train_df.iterrows():
        messages = [
            {"role": "system", "content": TRAINING_PROMPT},
            {"role": "user", "content": str(row["sent"])},
            {"role": "assistant", "content": str(row["norm"])},
        ]
        yield {"text": tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)}


def gen_batches_dev():
    """Yield chat-formatted validation examples."""
    for _, row in val_df.iterrows():
        messages = [
            {"role": "system", "content": TRAINING_PROMPT},
            {"role": "user", "content": str(row["sent"])},
            {"role": "assistant", "content": str(row["norm"])},
        ]
        yield {"text": tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)}


# GPU setup
torch.cuda.empty_cache()
gc.collect()
num_gpus = torch.cuda.device_count()
print(f"GPUs available: {num_gpus} | Effective batch size: {script_args.per_device_train_batch_size * num_gpus}")


# --- Model ---

def create_and_prepare_model(args: ScriptArguments):
    """Load base model, LoRA config, and tokenizer."""

    print("Loading model and tokenizer...")

    print(f"Loading model: {args.model_name}")

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        device_map="auto",
        token=True,
        attn_implementation="flash_attention_2",
    )

    peft_config = LoraConfig(
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        r=args.lora_r,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "v_proj"],
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)

    if tokenizer.chat_template is None:
        tokenizer.chat_template = "{% for message in messages %}\n{% if message['role'] == 'user' %}\n{{ '<|user|>\n' + message['content'] + eos_token }}\n{% elif message['role'] == 'assistant' %}\n{{ '<|assistant|>\n' + message['content'] + eos_token }}\n{% elif message['role'] == 'system' %}\n{{ '<|system|>\n' + message['content'] + eos_token }}\n{% endif %}\n{% if loop.last and add_generation_prompt %}\n{{ '<|assistant|>\n' }}\n{% endif %}\n{% endfor %}"

    tokenizer.add_special_tokens({"pad_token": "<|reserved_special_token_0|>"})
    tokenizer.padding_side = "left"
    model.config.pad_token_id = tokenizer.pad_token_id

    return model, peft_config, tokenizer

#                 {"role": "system", "content": TRAINING_PROMPT},
#                 {"role": "user", "content": sentence},
#                 {"role": "assistant", "content": category},
#             ]

#             # Format as text using tokenizer's chat template
#             formatted_text = tokenizer.apply_chat_template(
#                 messages, tokenize=False, add_generation_prompt=False
#             )

#             # Tokenize and truncate to max_length
#             encoded = tokenizer(
#                 formatted_text,
#                 truncation=True,
#                 max_length=max_length,
#                 padding=False,  # Don't pad yet
#                 return_tensors=None,  # Return lists, not tensors
#             )

#             # Store both text and tokens
#             formatted_data.append(
#                 {
#                     "text": formatted_text,
#                     "input_ids": encoded["input_ids"],
#                     "attention_mask": encoded["attention_mask"],
#                 }
#             )

#         return formatted_data

# print("Formatting and tokenizing datasets...")
# train_data = format_and_tokenize_data(train_df, max_length=1024)
# val_data = format_and_tokenize_data(val_df, max_length=1024)

# train_dataset = Dataset.from_list(train_data)
# val_dataset = Dataset.from_list(val_data)

# return train_dataset, val_dataset


# Training arguments with batch size adjustments for DataParallel
training_arguments = TrainingArguments(
    output_dir=script_args.output_dir,
    per_device_train_batch_size=script_args.per_device_train_batch_size,
    per_device_eval_batch_size=script_args.per_device_eval_batch_size,
    gradient_accumulation_steps=script_args.gradient_accumulation_steps,
    optim=script_args.optim,
    save_strategy="epoch",
    learning_rate=script_args.learning_rate,
    fp16=script_args.fp16,
    bf16=script_args.bf16,
    max_grad_norm=script_args.max_grad_norm,
    warmup_steps=script_args.warmup_steps,
    group_by_length=script_args.group_by_length,
    lr_scheduler_type=script_args.lr_scheduler_type,
    num_train_epochs=20,
    report_to="wandb",
    run_name=RUN_NAME,
    logging_steps=script_args.logging_steps,
)


model, peft_config, tokenizer = create_and_prepare_model(script_args)

train_dataset = Dataset.from_generator(gen_batches_train)
val_dataset = Dataset.from_generator(gen_batches_dev)
print(f"Train: {len(train_dataset)} | Val: {len(val_dataset)} samples")

trainer = SFTTrainer(
    model=model,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    peft_config=peft_config,
    processing_class=tokenizer,
    args=training_arguments,
)

print("\nStarting training...")
if script_args.resume_from_checkpoint:
    checkpoint_path = str(Path(script_args.output_dir) / script_args.resume_from_checkpoint)
    print(f"Resuming from {checkpoint_path}")
    trainer.train(resume_from_checkpoint=checkpoint_path)
else:
    trainer.train()
print("Training complete!")

output_dir = Path(script_args.output_dir) / "final_checkpoint"
print(f"Saving model to {output_dir}")
trainer.save_model(output_dir)
tokenizer.save_pretrained(output_dir)
