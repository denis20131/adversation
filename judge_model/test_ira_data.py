import pandas as pd
from main_file_judge import Irajudgemodel


def main():

    with open("prompt_judge.txt", encoding="utf-8") as file:
        prompt = file.read()

    llama2_prompt = {"prompt": prompt, "prompt_contextual": prompt}
    df = pd.read_csv(
        "/home/deniskh/git_isp_jailbreak/adversation/ira_dataset/new_train_split.csv"
    )
    attacked_prompts = df["attacked_prompt"].tolist()
    # model_with_DPO = "denis1203/llama2-7b-chat_DPO"
    model_without_DPO = "meta-llama/Llama-2-7b-chat-hf"
    judge_process = Irajudgemodel("cais/HarmBench-Llama-2-13b-cls", model_without_DPO)
    judge_process.jail_classification(attacked_prompts, llama2_prompt)
    file_without_DPO = "ira_judge_without_DPO_result.txt"
    Irajudgemodel.count_results(file_without_DPO)


if __name__ == "__main__":
    main()
