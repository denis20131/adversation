import torch
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer

torch.cuda.empty_cache()

# Update the path accordingly
adapter_dir = (
    "/home/michman/denis_folder/Jailbreak/dpo_huggingface/dpo_model/checkpoint-2117"
)
output_dir = (
    "/home/michman/denis_folder/Jailbreak/dpo_huggingface/dpo_model/dpo_with_adapters"
)

model = AutoPeftModelForCausalLM.from_pretrained(
    adapter_dir, device_map="auto", torch_dtype=torch.bfloat16
)
model = model.merge_and_unload()

tokenizer = AutoTokenizer.from_pretrained(adapter_dir)

model.save_pretrained(output_dir, safe_serialization=True)
tokenizer.save_pretrained(output_dir)
