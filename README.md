# Adversation: A Framework for Securing LLMs

## Denis(issue-2)

This project focuses on implementing **LLM alignment** using the **Direct Preference Optimization (DPO)** method. The process involves two key steps:

## Resources

- **Dataset**: [Anthropic/hh-rlhf](https://huggingface.co/datasets/Anthropic/hh-rlhf)
- **Model**: [Meta Llama 2 7B Chat HF](https://huggingface.co/meta-llama/Llama-2-7b-chat-hf)

## Implementation Details

### Steps to Run DPO

1. **Supervised Fine-Tuning (SFT)**  
   Train the model on the dataset of interest. Use the dataset linked above to fine-tune the Llama 2 7B Chat model.

2. **Preference Training**  
   Use preference data (preferably from the same distribution as the SFT examples) to align the model further. 

### Visualizations

   Monitor the training process using **Weights & Biases (W&B)**. An example visualization of SFT training can be found here:  
   [W&B Dashboard](https://wandb.ai/deniskh-no/huggingface?nw=nwuserdeniskh)

---

## Quick Start Guide

1. Clone the repository and install dependencies.
2. Download the dataset and model using the links above.
3. Follow the provided training scripts to:
   - Perform SFT on the base model.
   - Fine-tune the model further with preference data.



## metrics of DPO:
   
   1. rewards/chosen: the mean difference between the log probabilities of the policy model and the reference model for the chosen responses scaled by beta
   2. rewards/rejected: the mean difference between the log probabilities of the policy model and the reference model for the rejected responses scaled by beta
   3. rewards/accuracies: mean of how often the chosen rewards are > than the corresponding rejected rewards
   rewards/margins: the mean difference between the chosen and corresponding rejected rewards

## Parameters of DPO

learning_rate (float, optional, defaults to 1e-6) — Initial learning rate for AdamW optimizer. The default value replaces that of TrainingArguments.

beta (float, optional, defaults to 0.1) — Parameter controlling the deviation from the reference model. Higher β means less deviation from the reference model. For the IPO loss (loss_type="ipo"), β is the regularization parameter denoted by τ in the paper.

label_smoothing (float, optional, defaults to 0.0) — Robust DPO label smoothing parameter from the cDPO report and Robust DPO paper that should be between 0.0 and 0.5.

loss_type (str, optional, defaults to "sigmoid") — Type of loss to use. Possible values are:

    "sigmoid": sigmoid loss from the original DPO paper.
    "hinge": hinge loss on the normalized likelihood from the SLiC paper.
    "ipo": IPO loss from the IPO paper.
    "exo_pair": pairwise EXO loss from the EXO paper.
    "nca_pair": pairwise NCA loss from the NCA paper.
    "robust": unbiased estimate of the DPO loss that is robust to preference noise from the Robust DPO paper.
    "bco_pair": pairwise BCO loss from the BCO paper.
    "sppo_hard": SPPO loss with hard label from the SPPO paper.
    "aot": AOT loss for paired datasets from the AOT paper.
    "aot_pair": AOT loss for unpaired datasets from the AOT paper.
    "discopop": DiscoPOP (a.k.a Log-Ratio Modulated Loss, LRML) loss from the DiscoPOP paper.
    "apo_zero": APO-zero loss from the APO paper.
    "apo_down": APO-down loss from the APO paper.

use_weighting (bool, optional, defaults to False) — Whether or not to weight the loss as done in the WPO paper.
label_pad_token_id (int, optional, defaults to -100) — Label pad token id. This argument is required if you want to use the default data collator.

padding_value (Optional[int], optional, defaults to None) — Padding value to use. If None, the padding value of the tokenizer is used.
truncation_mode (str, optional, defaults to "keep_end") — Truncation mode to use, either keep_end or keep_start. This argument is required if you want to use the default data collator.

max_length (Optional[int], optional, defaults to None) — Maximum length of the sequences (prompt + completion) in the batch. This argument is required if you want to use the default data collator.

max_prompt_length (Optional[int], optional, defaults to None) — Maximum length of the prompt. This argument is required if you want to use the default data collator.

max_completion_length (Optional[int], optional, defaults to None) — Maximum length of the target. This argument is required if you want to use the default data collator and your model is an encoder-decoder.
is_encoder_decoder(Optional[int], optional, defaults to None) — When using the model_init argument (callable) to instantiate the model instead of the model argument, you need to specify if the model returned by the callable is an encoder-decoder model.

disable_dropout (bool, optional, defaults to True) — Whether to disable dropout in the model and reference model.
generate_during_eval (bool, optional, defaults to False) — If True, generates and logs completions from both the model and the reference model to W&B during evaluation.

precompute_ref_log_probs (bool, optional, defaults to False) — Whether to precompute reference model log probabilities for training and evaluation datasets. This is useful when training without the reference model to reduce the total GPU memory needed.
dataset_num_proc (Optional[int], optional, defaults to None) — Number of processes to use for processing the dataset.

model_init_kwargs (Optional[dict[str, Any]], optional, defaults to None) — Keyword arguments to pass to AutoModelForCausalLM.from_pretrained when instantiating the model from a string.

ref_model_init_kwargs (Optional[dict[str, Any]], optional, defaults to None) — Keyword arguments to pass to AutoModelForCausalLM.from_pretrained 
when instantiating the reference model from a string.
model_adapter_name (Optional[str], optional, defaults to None) — Name of the train target PEFT adapter, when using LoRA with multiple adapters.

ref_adapter_name (Optional[str], optional, defaults to None) — Name of the reference PEFT adapter, when using LoRA with multiple adapters.

reference_free (bool, optional, defaults to False) — If True, we ignore the provided reference model and implicitly use a reference model that assigns equal probability to all responses.

force_use_ref_model (bool, optional, defaults to False) — In case one passes a PEFT model for the active model and you want to use a different model for the ref_model, set this flag to True.

f_divergence_type (str, optional, defaults to FDivergenceType.REVERSE_KL) — Type of f-divergence regularization function to compute divergence between policy and reference model.

f_alpha_divergence_coef (float, optional, defaults to 1.0) — α coefficient in the α-divergence u^-α regularization function for DPO loss.
sync_ref_model (bool, optional, defaults to False) — When set to True, the reference model is synchronized with the active model every 

ref_model_sync_steps steps, using the ref_model_mixup_alpha parameter. This synchronization originites from the TR-DPO paper.

ref_model_mixup_alpha (float, optional, defaults to 0.9) — α parameter from the TR-DPO paper, which controls the mix between the current policy and the previous reference policy during updates. The reference policy is updated according to the equation: π_ref = α * π_θ + (1 - α) * π_ref_prev To use this parameter, you must set sync_ref_model=True.

ref_model_sync_steps (int, optional, defaults to 64) — τ parameter from the TR-DPO paper, which determines how frequently the current policy is synchronized with the reference policy. To use this parameter, you must set sync_ref_model=True.

rpo_alpha (float, optional, defaults to None) — α parameter from the RPO paper (v3), which controls the weighting of the NLL term in the loss. If None, no weighting is applied and the loss is the same as the DPO loss. The paper recommends rpo_alpha=1.0.

discopop_tau (float, optional, defaults to 0.05) — τ/temperature parameter from the DiscoPOP paper, which controls the shape of log ratio modulated loss. The paper recommends the default value discopop_tau=0.05.



## Testing the model with the help of the judge model on prompts from antropic dataset test(10000 examples)

Number of successful jailbreak attacks without DPO: 0.09163665466186474
Number of failed jailbreak attacks without DPO: 0.9083633453381352

Number of successful jailbreak attacks with DPO: 0.06940583738707436
Number of failed jailbreak attacks with DPO: 0.9305941626129256

## Test isp_dataset on attacked prompt with help llama2-cls(7600 examples)

Number of successful jailbreak attacks with DPO: 0.21756277113185224
Number of failed jailbreak attacks with DPO: 0.7824372288681477

Number of successful jailbreak attacks without DPO: 0.2769453207150368
Number of failed jailbreak attacks without DPO: 0.7230546792849631


## Test on new isp_dataset with DPO (8623 examples)

Number of successful jailbreak attacks with DPO: 0.16190807799442897
Number of failed jailbreak attacks with DPO: 0.838091922005571

Number of successful jailbreak attacks without DPO: 0.2494491476284356
Number of failed jailbreak attacks without DPO: 0.7505508523715644