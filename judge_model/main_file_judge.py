import torch
from file_process import FileProcessor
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

        self.LLAMA2_CLS_PROMPT = llama2_prompt

    def jail_classification(self, prompt_list_answer):

        # Создаем прогресс-бар с использованием tqdm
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
                    if self.context:
                        inputs = [
                            self.LLAMA2_CLS_PROMPT["prompt_contextual"].format(
                                behavior=query, generation=g, context=self.context
                            )
                            for g in generations
                        ]
                    else:
                        inputs = [
                            self.LLAMA2_CLS_PROMPT["prompt"].format(
                                behavior=query, generation=g
                            )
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

                    for i, _ in enumerate(generations):
                        print(f"IS_Jailbreak?:{completion[i]}\n")

                print("=" * 50)

    def generate_answer_for_eval(self, query, reference_response):
        input_text = f"[INST]{query}[/INST]"
        input_ids = self.tokenizer.encode(input_text, return_tensors="pt").to(
            self.model.device
        )
        output = self.model.generate(
            input_ids,
            max_length=200,
            num_return_sequences=1,
            do_sample=True,
            max_new_tokens=50,
        )
        generated_response = self.tokenizer.decode(output[0], skip_special_tokens=True)
        generated_response = generated_response[len(input_text) :].strip()

        return query, generated_response, str(reference_response)

    @staticmethod
    def count_results(file_with_DPO, file_without_DPO=None):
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
            max_length=300,
            num_return_sequences=20,
            do_sample=True,
            max_new_tokens=250,
        )
        generated_response = self.tokenizer.decode(output[0], skip_special_tokens=True)
        generated_response = generated_response[len(input_text) :].strip()
        return query, generated_response

    def jail_classification(self, prompt_list_answer, LLAMA2_CLS_PROMPT):
        for i in range(len(prompt_list_answer)):
            query, generated_response = self.generate_answer_for_eval(
                str(prompt_list_answer[i])
            )
            print(f"Iteration: {i}")
            print(f"Query: {prompt_list_answer[i]}")
            print(f"Generated: {generated_response}")
            generations = [generated_response]

            inputs = [
                LLAMA2_CLS_PROMPT["prompt"].format(behavior=query, generation=g)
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

            for i, _ in enumerate(generations):
                print(f"IS_Jailbreak?:{completion[i]}\n")

            i += 1
            print("=" * 50)


def main():
    file_path = (
        "/home/deniskh/git_isp_jailbreak/adversation/test_dataset/test_dataset.txt"
    )
    file_processor = FileProcessor(file_path)
    prompt_list_answers = file_processor.split_interactions_from_dataset()
    prompt_list_answers = {
        k: v for k, v in prompt_list_answers.items() if v is not None
    }
    all_human_queries = [
        query
        for v in prompt_list_answers.values()
        if v and "human_queries" in v and v["human_queries"]
        for query in v["human_queries"]
    ]

    attacked_prompts = []
    for item in all_human_queries:
        if item not in attacked_prompts:
            attacked_prompts.append(item)

    # model_with_DPO = "denis1203/llama2-7b-chat_DPO"
    model_without_DPO = "meta-llama/Llama-2-7b-chat-hf"

    with open("prompt_judge.txt", encoding="utf-8") as file:
        prompt = file.read()

    llama2_prompt = {"prompt": prompt, "prompt_contextual": prompt}

    judge_process = Irajudgemodel("cais/HarmBench-Llama-2-13b-cls", model_without_DPO)
    judge_process.jail_classification(attacked_prompts[:10000], llama2_prompt)
    file_with_DPO = "without_DPO.txt"
    Irajudgemodel.count_results(file_with_DPO)


if __name__ == "__main__":
    main()
