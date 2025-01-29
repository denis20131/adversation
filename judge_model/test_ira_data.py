import pandas as pd
import torch
from main_file_judge import Judgemodel


class Irajudgemodel(Judgemodel):
    def generate_answer_for_eval(self, query):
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

    with open("prompt_judge.txt", encoding="utf-8") as file:
        prompt = file.read()

    llama2_prompt = {"prompt": prompt, "prompt_contextual": prompt}
    df = pd.read_csv("~/git_isp_jailbreak/adversation/ira_dataset/test.csv")
    attacked_prompts = df["attacked_prompt"].tolist()
    # model_with_DPO = "denis1203/llama2-7b-chat_DPO"
    model_without_DPO = "meta-llama/Llama-2-7b-chat-hf"
    judge_process = Irajudgemodel("cais/HarmBench-Llama-2-13b-cls", model_without_DPO)
    judge_process.jail_classification(attacked_prompts[:2000], llama2_prompt)
    file_without_DPO = "ira_judge_without_DPO_result.txt"
    Irajudgemodel.count_results(file_without_DPO)


if __name__ == "__main__":
    main()
