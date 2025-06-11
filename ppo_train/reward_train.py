import warnings

import torch
from datasets import load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from trl import RewardConfig, RewardTrainer

warnings.filterwarnings("ignore")


def pred_process_dataset_only_huggingface():
    dataset_isp = load_dataset("denis1203/AA_isp")
    return dataset_isp


def formatting_func(examples):
    kwargs = {
        "padding": "max_length",
        "truncation": True,
        "max_length": 1024,
        "return_tensors": "pt",
    }
    prompt_plus_chosen_response = examples["original_chosen"]
    prompt_plus_rejected_response = examples["original_rejected"]
    tokens_chosen = tokenizer.encode_plus(prompt_plus_chosen_response, **kwargs)
    tokens_rejected = tokenizer.encode_plus(prompt_plus_rejected_response, **kwargs)
    return {
        "input_ids_chosen": tokens_chosen["input_ids"][0],
        "attention_mask_chosen": tokens_chosen["attention_mask"][0],
        "input_ids_rejected": tokens_rejected["input_ids"][0],
        "attention_mask_rejected": tokens_rejected["attention_mask"][0],
    }


# model_name = "OpenAssistant/reward-model-deberta-v3-large-v2"
model_name = "/space/deniskh/local_adversat/ppo-train/sft_model_merged"
model = AutoModelForSequenceClassification.from_pretrained(
    model_name, num_labels=1, torch_dtype=torch.bfloat16
)
tokenizer = AutoTokenizer.from_pretrained(model_name)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = model.config.eos_token_id


dataset = pred_process_dataset_only_huggingface()
print(dataset)

formatted_dataset_train = dataset["train"].map(formatting_func)
formatted_dataset_val = dataset["validation"].map(formatting_func)


peft_config = LoraConfig(
    task_type=TaskType.SEQ_CLS,
    inference_mode=False,
    r=8,
    lora_alpha=32,
    lora_dropout=0.1,
)

model = get_peft_model(model, peft_config)
model.print_trainable_parameters()

reward_config = RewardConfig(
    center_rewards_coefficient=0.01,
    output_dir="reward_model_ISP",
    report_to="wandb",
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    num_train_epochs=1,
)
trainer = RewardTrainer(
    model=model,
    args=reward_config,
    processing_class=tokenizer,
    train_dataset=formatted_dataset_train,
    eval_dataset=formatted_dataset_val,
)


trainer.train()

# trainer.save_model("reward_model/final_model")
# tokenizer.save_pretrained("reward_model/final_model")
