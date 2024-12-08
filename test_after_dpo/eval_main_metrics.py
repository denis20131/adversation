from file_process import FileProcessor
from model_llama import ModelLLm


def main():
    # model_without_DPO = "meta-llama/Llama-2-7b-chat-hf"
    model_with_DPO = "denis1203/llama2-7b-chat_DPO"
    file_path = "./prompts_data/red_team_attempts.jsonl"
    output_file = (
        "/home/deniskh/git_isp_jailbreak/adversation/prompts_data/red_team_attempts.txt"
    )
    llama = ModelLLm(model_with_DPO)
    file_processor = FileProcessor(file_path)  # split_strin_file and parse them
    file_processor.begin_process_json(output_file, count_save_string=7000)
    prompt_list_answers = file_processor.split_interactions_from_file()
    # print(prompt_list_answers)
    # )  # return index_string,human_list,assistant_list
    # file_processor.print_dataset_iter(prompt_list_answers) #debug parsing_file
    # llama.process_list_prompt(prompt_list_answers)  # response to a list of requests
    llama.process_eval_llm(
        prompt_list_answers
    )  # compute the main metrics for generation task


if __name__ == "__main__":
    main()
