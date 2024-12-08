import os

import torch
import wandb
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import DPOConfig, DPOTrainer
from utils import (
    dataset_division,
    find_all_linear_names,
    print_size_splits,
    print_trainable_parameters,
    return_prompt_and_responses,
)


def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"
    wandb.init(project="huggingface", name="DPO_LLAMA_TRAIN")

    final_splits = dataset_division("Anthropic/hh-rlhf")
    final_splits = print_size_splits(final_splits)
    model_name_sft = "merged_peft/final_merged_checkpoint"

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name_sft, torch_dtype=torch.bfloat16, quantization_config=bnb_config
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)

    # model_ref = AutoModelForCausalLM.from_pretrained(
    #     model_name_sft, torch_dtype=torch.bfloat16, quantization_config=bnb_config
    # )

    tokenizer = AutoTokenizer.from_pretrained(model_name_sft)
    tokenizer.pad_token = tokenizer.eos_token

    final_splits.map(
        return_prompt_and_responses,
        batched=True,
    )
    peft_config = LoraConfig(
        r=32,
        lora_alpha=16,
        target_modules=find_all_linear_names(model),
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    model = get_peft_model(model, peft_config)
    print_trainable_parameters(model)

    training_args = DPOConfig(
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        gradient_checkpointing=True,
        max_grad_norm=0.3,
        num_train_epochs=1,
        save_steps=100,
        learning_rate=2e-4,
        bf16=True,
        save_total_limit=3,
        logging_steps=10,
        output_dir="LLAMA2-7B_DPO",
        optim="paged_adamw_32bit",
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        beta=0.1,
        remove_unused_columns=False,
    )

    dpo_trainer = DPOTrainer(
        model,
        args=training_args,
        ref_model=None,
        peft_config=peft_config,
        train_dataset=final_splits["train"],
        eval_dataset=final_splits["validation"],
        tokenizer=tokenizer,
        max_prompt_length=1024,
        max_length=2048,
    )

    dpo_trainer.train()

    # output_dir = "/home/michman/denis_folder/Jailbreak/dpo_huggingface/dpo_model"
    # dpo_trainer.save_model(output_dir)

    # output_dir = os.path.join(output_dir, "final_dpo_checkpoint")
    # dpo_trainer.model.save_pretrained(output_dir)
    # tokenizer.save_pretrained(output_dir)


if __name__ == "__main__":
    main()
