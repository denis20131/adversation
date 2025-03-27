accelerate launch --config_file ./deepspeed_zero3.yaml \
    ppo_two.py \
    --dataset_name Anthropic/hh-rlhf \
    --output_dir llama-ppo \
    --num_ppo_epochs 1 \
    --num_mini_batches 1 \
    --learning_rate 3e-6 \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps 1 \
    --total_episodes 10000 \
    --model_name_or_path denis1203/llama-SFT-update \
    --sft_model_path denis1203/llama-SFT-update \
    --reward_model_path denis1203/llama-REWARD-update\
    --local_rollout_forward_batch_size 1 \
    --missing_eos_penalty 1.0 