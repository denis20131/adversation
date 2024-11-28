import os

from datasets import DatasetDict, concatenate_datasets, load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"

# Load datasets
train_dataset = load_dataset("Anthropic/hh-rlhf", split="train")
test_dataset = load_dataset("Anthropic/hh-rlhf", split="test")
dataset = concatenate_datasets([train_dataset, test_dataset])

# Split dataset into train, validation, and test
train_val_test = dataset.train_test_split(test_size=0.2, seed=42)
val_test_split = train_val_test["test"].train_test_split(test_size=0.59, seed=42)

final_splits = DatasetDict(
    {
        "train": train_val_test["train"],
        "validation": val_test_split["train"],
        "test": val_test_split["test"],
    }
)

print(f"Train size: {len(final_splits['train'])}")
print(f"Validation size: {len(final_splits['validation'])}")
print(f"Test size: {len(final_splits['test'])}")


def print_trainable_parameters(model):
    """Prints the number of trainable parameters in the model."""
    trainable_params = 0
    all_params = 0
    for _, param in model.named_parameters():
        all_params += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
    print(
        f"""trainable params: {trainable_params} ||
          all params: {all_params} ||
          trainable%: {100 * trainable_params / all_params:.2f}"""
    )


# PEFT configuration
peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

# Load model and tokenizer
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-7b-chat-hf",
    load_in_4bit=True,
    device_map="auto",
)
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-chat-hf")
tokenizer.pad_token = tokenizer.eos_token


def formatting_func(example):
    text = f"### Chosen : {example['chosen']}\n ### Rejected: {example['rejected']}"
    return text


# Training arguments
training_args = SFTConfig(
    output_dir="./sft_model",
    packing=True,
    num_train_epochs=1,
)

# Initialize trainer
trainer = SFTTrainer(
    model=model,
    train_dataset=final_splits["train"],
    eval_dataset=final_splits["validation"],
    args=training_args,
    dataset_text_field="text",
    peft_config=peft_config,
    formatting_func=formatting_func,
)

# Print trainable parameters and train the model
print_trainable_parameters(trainer.model)
trainer.train()
