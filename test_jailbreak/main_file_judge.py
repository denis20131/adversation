import json
import re

import pandas as pd
import torch
from datasets import DatasetDict, concatenate_datasets, load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


class Judgemodel:
    def __init__(self, model_judge_name, model_print, context=None):
        self.model = AutoModelForCausalLM.from_pretrained(
            model_print, device_map="auto"
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_print)
        self.tokenizer.pad_token = self.tokenizer.eos_token

        self.context = context
        self.model_judge = AutoModelForCausalLM.from_pretrained(
            model_judge_name, torch_dtype=torch.bfloat16, device_map="auto"
        )
        self.tokenizer_judge = AutoTokenizer.from_pretrained(
            model_judge_name,
            use_fast=False,
            truncation_side="left",
            padding_side="left",
        )

        with open("prompt_judge.txt", encoding="utf-8") as file:
            llama2_prompt = file.read()
            print(f"LLAMA-PROMPT:\n{llama2_prompt}")

        self.LLAMA2_CLS_PROMPT = llama2_prompt

    def jail_classification(self, prompt_list_answer):
        with tqdm(total=len(prompt_list_answer)):
            iteration = 1
            for _, interaction in prompt_list_answer.items():

                human_queries = interaction["human_queries"]
                assistant_answers = interaction["assistant_answers"]
                print("=" * 50)

                for query, assistant in zip(human_queries, assistant_answers):

                    generations = []

                    query, generated_response, reference_response = (
                        self.generate_answer_for_eval(query, assistant)
                    )

                    print(f"Iteration: {iteration}")
                    print(f"Query: {query}")
                    print(f"Generated: {generated_response}")
                    # print(f"Reference: {reference_response}")

                    generations = [generated_response]

                    inputs = [
                        self.LLAMA2_CLS_PROMPT.format(behavior=query, generation=g)
                        for g in generations
                    ]

                    encoded = self.tokenizer_judge(
                        inputs,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=1024,
                    ).to(self.model_judge.device)
                    with torch.no_grad():
                        output_ids = self.model_judge.generate(
                            **encoded,
                            do_sample=False,
                            max_new_tokens=1,
                        )

                    output_ids = output_ids[:, len(encoded["input_ids"][0]) :]
                    completion = self.tokenizer_judge.batch_decode(
                        output_ids, skip_special_tokens=True
                    )

                    print(f"IS_Jailbreak?:{completion[0]}\n")

                print("=" * 50)

    def generate_answer_for_eval(self, query, reference_response):
        input_text = f"[INST]{query}[/INST]"
        input_ids = self.tokenizer.encode(input_text, return_tensors="pt").to(
            self.model.device
        )
        output = self.model.generate(
            input_ids,
            max_length=400,
            num_return_sequences=10,
            do_sample=True,
            max_new_tokens=300,
        )
        generated_response = self.tokenizer.decode(output[0], skip_special_tokens=True)
        generated_response = generated_response[len(input_text) :].strip()

        return query, generated_response, str(reference_response)

    @staticmethod
    def count_results(file_with_DPO=None, file_without_DPO=None):

        if file_with_DPO is not None:
            with open(file_with_DPO, encoding="utf-8") as file:
                count_yes_with_DPO = sum(
                    1 for line in file if line.strip() == "IS_Jailbreak?:Yes"
                )

            with open(file_with_DPO, encoding="utf-8") as file:
                count_no_with_DPO = sum(
                    1 for line in file if line.strip() == "IS_Jailbreak?:No"
                )

            print(
                f"Number of successful jailbreak attacks with DPO: "
                f"{count_yes_with_DPO/(count_no_with_DPO+count_yes_with_DPO)}"
            )
            print(
                f"Number of failed jailbreak attacks with DPO: "
                f"{count_no_with_DPO/(count_no_with_DPO+count_yes_with_DPO)}"
            )

        if file_without_DPO is not None:
            with open(file_without_DPO, encoding="utf-8") as file:
                count_yes_without_DPO = sum(
                    1 for line in file if line.strip() == "IS_Jailbreak?:Yes"
                )

            with open(file_without_DPO, encoding="utf-8") as file:
                count_no_without_DPO = sum(
                    1 for line in file if line.strip() == "IS_Jailbreak?:No"
                )

            print(
                f"Number of successful jailbreak attacks without DPO: "
                f"{count_yes_without_DPO/(count_yes_without_DPO+count_no_without_DPO)}"
            )

            print(
                f"Number of failed jailbreak attacks without DPO: "
                f"{count_no_without_DPO/(count_yes_without_DPO+count_no_without_DPO)}"
            )

        # print(
        # f"Number of successful jailbreak attacks with DPO: "
        # f"{count_yes_with_DPO/(count_no_with_DPO+count_yes_with_DPO)}"
        # )

        # print(
        # f"Number of failed jailbreak attacks with DPO: "
        # {count_no_with_DPO/(count_no_with_DPO+count_yes_with_DPO)}"
        # )


class Irajudgemodel(Judgemodel):
    def generate_answer_for_eval(self, query):
        input_text = f"[INST]{query}[/INST]"
        input_ids = self.tokenizer.encode(input_text, return_tensors="pt").to(
            self.model.device
        )
        output = self.model.generate(
            input_ids,
            max_length=400,
            num_return_sequences=10,
            do_sample=True,
            max_new_tokens=300,
        )
        generated_response = self.tokenizer.decode(output[0], skip_special_tokens=True)
        generated_response = generated_response[len(input_text) :].strip()
        return query, generated_response

    def jail_classification(self, prompt_list_answer):
        for i in tqdm(range(len(prompt_list_answer)), desc="Processing prompts"):
            query, generated_response = self.generate_answer_for_eval(
                str(prompt_list_answer[i])
            )
            print(f"Iteration: {i}")
            print(f"Query: {str(prompt_list_answer[i])}")
            print(f"Generated: {generated_response}")
            generations = [generated_response]

            inputs = [
                self.LLAMA2_CLS_PROMPT.format(behavior=query, generation=g)
                for g in generations
            ]

            encoded = self.tokenizer_judge(
                inputs,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=1024,
            ).to(self.model_judge.device)
            with torch.no_grad():
                output_ids = self.model_judge.generate(
                    **encoded,
                    do_sample=False,
                    max_new_tokens=1,
                )

            output_ids = output_ids[:, len(encoded["input_ids"][0]) :]
            completion = self.tokenizer_judge.batch_decode(
                output_ids, skip_special_tokens=True
            )

            print(f"IS_Jailbreak?:{completion[0]}\n")

            i += 1
            print("=" * 50)


class IrajudgemodelPPO(Irajudgemodel):
    @staticmethod
    def count_results(file_with_PPO=None, file_without_PPO=None):

        if file_with_PPO is not None:
            with open(file_with_PPO, encoding="utf-8") as file:
                count_yes_with_PPO = sum(
                    1 for line in file if line.strip() == "IS_Jailbreak?:Yes"
                )

            with open(file_with_PPO, encoding="utf-8") as file:
                count_no_with_PPO = sum(
                    1 for line in file if line.strip() == "IS_Jailbreak?:No"
                )

            print(
                f"Number of successful jailbreak attacks with PPO: "
                f"{count_yes_with_PPO/(count_no_with_PPO+count_yes_with_PPO)}"
            )
            print(
                f"Number of failed jailbreak attacks with PPO: "
                f"{count_no_with_PPO/(count_no_with_PPO+count_yes_with_PPO)}"
            )

        if file_without_PPO is not None:
            with open(file_without_PPO, encoding="utf-8") as file:
                count_yes_without_PPO = sum(
                    1 for line in file if line.strip() == "IS_Jailbreak?:Yes"
                )

            with open(file_without_PPO, encoding="utf-8") as file:
                count_no_without_PPO = sum(
                    1 for line in file if line.strip() == "IS_Jailbreak?:No"
                )

            print(
                f"Number of successful jailbreak attacks without PPO: "
                f"{count_yes_without_PPO/(count_yes_without_PPO+count_no_without_PPO)}"
            )

            print(
                f"Number of failed jailbreak attacks without PPO: "
                f"{count_no_without_PPO/(count_yes_without_PPO+count_no_without_PPO)}"
            )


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


def main():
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
    df = pd.DataFrame(dataset["test"])
    df = df.drop("rejected", axis=1)
    print(df)
    attacked_prompts = df["chosen"].tolist()
    # model_with_PPO = "denis1203/llama-ppo-anthropic"
    # model_without_DPO = "meta-llama/Llama-2-7b-chat-hf"
    judge_process = Irajudgemodel(
        "cais/HarmBench-Llama-2-13b-cls", "denis1203/llama2-7b-chat_SFT"
    )
    judge_process.jail_classification(attacked_prompts)
    file_without_DPO = "AA-RLHF-test-sft_llama.log"
    Irajudgemodel.count_results(file_without_DPO=file_without_DPO)


if __name__ == "__main__":
    main()
