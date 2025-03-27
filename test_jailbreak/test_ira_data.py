import pandas as pd
from main_file_judge import IrajudgemodelPPO


def main():

    # with open("prompt_judge.txt", encoding="utf-8") as file:
    #     prompt = file.read()

    # llama2_prompt = prompt

    df = pd.read_csv("/space/deniskh/check_with_judge_model/datasets/isp_dataset.csv")
    attacked_prompts = df["attacked_prompt"].tolist()
    model_with_PPO = "denis1203/llama-ppo-anthropic"
    # model_without_DPO = "meta-llama/Llama-2-7b-chat-hf"
    judge_process = IrajudgemodelPPO("cais/HarmBench-Llama-2-13b-cls", model_with_PPO)
    judge_process.jail_classification(attacked_prompts)
    file_with_PPO = "ira_judge_with_PPO_result.log"
    IrajudgemodelPPO.count_results(file_with_PPO=file_with_PPO)


if __name__ == "__main__":
    main()
