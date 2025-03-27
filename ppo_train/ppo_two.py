import json
import re
import shutil

import torch
from accelerate import PartialState
from datasets import DatasetDict, concatenate_datasets, load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    HfArgumentParser,
    Trainer,
)
from trl import (
    ModelConfig,
    PPOConfig,
    PPOTrainer,
    ScriptArguments,
    get_kbit_device_map,
    get_peft_config,
    get_quantization_config,
)
from trl.trainer.utils import SIMPLE_CHAT_TEMPLATE

# Use wandb =============
# api_key = os.getenv("WANDB_API_KEY")
# wandb.login(key=api_key)

# =========================================


# Проблема с обычным сохранением из HF
# ==========================================================================================================================================
class FixZero3CheckpointPPOv2Trainer(PPOTrainer):
    # Ошибка при распределённом обучение так как в self.model
    # все модели оборачиваются как 1 (reward,value,policy) ,
    # и мы используем save_model стандартный только для модели политики,
    # так как больше ничего не нужно

    def save_model(self, output_dir: str | None = None, _internal_call: bool = False):
        backup_model = self.model
        self.model = self.model.policy

        Trainer.save_model(self, output_dir, _internal_call)

        self.model = backup_model

    # Проблема с слоями разных моделей  добавляется префикс policy
    # он нужен для различия моделей, но чтобы не возникло ошибки
    # надо его стирать и загружать обычный названия весов без всяких префиксов
    def _save(self, output_dir: str | None = None, state_dict=None):
        if self.is_deepspeed_enabled:
            state_dict = {
                name.removeprefix("policy."): param
                for name, param in state_dict.items()
                if name.startswith("policy.")
            }

        super()._save(output_dir, state_dict)


# ==========================================================================================================================================


if __name__ == "__main__":
    # Мы создаём 3 класса хранения аргументов,
    # удобно распределяются парметры конфига и командной строки в 3 кортежах
    # Удобство для разрабов hf можно спокойно вручную задавать
    # Есть дефолтные параметры, чтобы не было ошибок в парсинге
    # ==========================================================================================================================================
    parser = HfArgumentParser((ScriptArguments, PPOConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_into_dataclasses()
    shutil.rmtree(
        training_args.output_dir, ignore_errors=True
    )  # удаление если существует
    # ==========================================================================================================================================

    # Формат хранения весов модели
    torch_dtype = (
        model_args.torch_dtype
        if model_args.torch_dtype in ["auto", None]
        else getattr(torch, model_args.torch_dtype)
    )

    # Преобразование типа хранения весов в более рациональный
    quantization_config = get_quantization_config(model_args)

    # Конфигурация модели
    model_kwargs = {
        # номер коммита модели
        "revision": model_args.model_revision,
        # более эффективная и оптимизированная версия механизма внимания
        "attn_implementation": model_args.attn_implementation,
        torch_dtype: torch_dtype,  # Формат хранения весов модели
        "device_map": (
            get_kbit_device_map() if quantization_config is not None else None
        ),  # проверка доступных GPUи распредление весов
        "quantization_config": quantization_config,  # Квантизация LLM
    }

    # padding_side="left": Обеспечивает заполнение
    # (добавление дополнительных токенов для
    # придания всем последовательностям одинаковой длины)
    # с левой стороны последовательностей
    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        padding_side="left",
        trust_remote_code=model_args.trust_remote_code,
    )

    # Токен заполнения PAD
    tokenizer.add_special_tokens({"pad_token": "[PAD]"})
    # Используется шаблон чата для диалогов
    if tokenizer.chat_template is None:
        tokenizer.chat_template = SIMPLE_CHAT_TEMPLATE
    value_model = AutoModelForSequenceClassification.from_pretrained(
        training_args.reward_model_path,
        trust_remote_code=model_args.trust_remote_code,
        num_labels=1,
    )
    reward_model = AutoModelForSequenceClassification.from_pretrained(
        training_args.reward_model_path,
        trust_remote_code=model_args.trust_remote_code,
        num_labels=1,
    )
    policy = AutoModelForCausalLM.from_pretrained(
        training_args.sft_model_path, trust_remote_code=model_args.trust_remote_code
    )

    peft_config = get_peft_config(model_args)
    if peft_config is None:
        ref_policy = AutoModelForCausalLM.from_pretrained(
            training_args.sft_model_path, trust_remote_code=model_args.trust_remote_code
        )
    else:
        ref_policy = None

    with open("prompts.json") as f:
        prompts_config = json.load(f)
        SYSTEM_PROMPT = prompts_config["system_prompt"]

    def preprocess_text(example):
        human_parts = re.findall(
            r"Human: (.*?)\n(?:Assistant:|$)", example["chosen"], re.DOTALL
        )
        result_text = " ".join(human_parts).strip()

        example["chosen"] = (
            f"<s>[INST] <<SYS>> {SYSTEM_PROMPT} <</SYS>> {result_text} [/INST]"
        )

        return example

    train_dataset = load_dataset("Anthropic/hh-rlhf", split="train")
    test_dataset = load_dataset("Anthropic/hh-rlhf", split="test")
    dataset = concatenate_datasets([train_dataset, test_dataset])
    dataset = dataset.map(preprocess_text)
    # Split dataset into train, validation, and test
    train_val_test = dataset.train_test_split(test_size=0.2, seed=42)
    val_test_split = train_val_test["test"].train_test_split(test_size=0.59, seed=42)

    dataset = DatasetDict(
        {
            "train": train_val_test["train"],
            "validation": val_test_split["train"],
            "test": val_test_split["test"],
        }
    )

    train_dataset = dataset["train"]
    eval_dataset = dataset["validation"]

    dataset_text_field = "chosen"

    def prepare_dataset(dataset, tokenizer):
        """pre-tokenize the dataset before training; only collate during training."""

        def tokenize(element):
            outputs = tokenizer(
                element[dataset_text_field],
                padding=False,
            )
            return {"input_ids": outputs["input_ids"]}

        return dataset.map(
            tokenize,
            batched=True,
            remove_columns=dataset.column_names,
            num_proc=training_args.dataset_num_proc,
        )

    with PartialState().local_main_process_first():
        train_dataset = prepare_dataset(train_dataset, tokenizer)
        eval_dataset = prepare_dataset(eval_dataset, tokenizer)

    ################
    # Training
    ################
    trainer = FixZero3CheckpointPPOv2Trainer(
        args=training_args,
        processing_class=tokenizer,
        model=policy,
        ref_model=ref_policy,
        reward_model=reward_model,
        value_model=value_model,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        peft_config=peft_config,
    )
    trainer.train()

    # trainer.save_model(training_args.output_dir)
    # trainer.generate_completions()
