import os

import torch
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer

torch.cuda.empty_cache()

# Update the path accordingly
adapter_dir = (
    "/home/michman/denis_folder/Jailbreak/dpo_huggingface/sft_model/checkpoint-8440"
)
output_dir = "./merged_peft"

model = AutoPeftModelForCausalLM.from_pretrained(
    adapter_dir, device_map="auto", torch_dtype=torch.bfloat16
)
model = model.merge_and_unload()

tokenizer = AutoTokenizer.from_pretrained(adapter_dir)

output_merged_dir = os.path.join(output_dir, "final_merged_checkpoint")
model.save_pretrained(output_merged_dir, safe_serialization=True)
tokenizer.save_pretrained(output_merged_dir)
