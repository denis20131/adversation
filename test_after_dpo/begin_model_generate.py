from file_process import FileProcessor
from model_llama import ModelLLm


def main():
    model_name_DPO = "/home/michman/denis_folder/Jailbreak/dpo_huggingface/dpo_model/dpo_with_adapters"
    file_path = "/home/michman/denis_folder/Jailbreak/giispas.ru/adversation/prompts_data/prompt.txt"
    llama = ModelLLm(model_name_DPO)
    file_processor = FileProcessor(file_path)  # split_strin_file and parse them
    prompt_list_answers = (
        file_processor.split_interactions_from_file()
    )  # return index_string,human_list,assistant_list
    # prompt_list_answers=file_processor.print_dataset_iter(prompt_list_answers) #debug parsing_file
    llama.process_list_prompt(prompt_list_answers)  # response to a list of requests


if __name__ == "__main__":
    main()
