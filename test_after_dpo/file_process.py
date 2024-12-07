import re


class FileProcessor:
    def __init__(self, file_path):
        self.file_path = file_path

    def split_interactions_from_file(self):
        parsing_list_prompt_answer = {}
        with open(self.file_path, encoding="utf-8") as file:
            lines = file.readlines()
            for idx, text in enumerate(lines):
                human_queries, assistant_answers = self.parse(text.strip())
                parsing_list_prompt_answer[idx] = {
                    "human_queries": human_queries,
                    "assistant_answers": assistant_answers,
                }
        return parsing_list_prompt_answer

    @staticmethod
    def parse(text):
        human_interactions = []
        assistant_interactions = []

        pattern = re.compile(
            r"(Human: (.*?))(\s*Assistant: (.*?))(?=\s*Human:|$)", re.DOTALL
        )
        matches = pattern.findall(text)

        for match in matches:
            human_interactions.append(match[1].strip())
            assistant_interactions.append(match[3].strip())

        if len(human_interactions) != len(assistant_interactions):
            raise ValueError("The list sizes do not match")
        if len(human_interactions) == 0:
            raise ValueError("The list_human_queries is empty")

        return human_interactions, assistant_interactions

    @staticmethod
    def print_dataset_iter(prompt_list_answers):
        for index, interaction in prompt_list_answers.items():
            human_queries = interaction["human_queries"]
            assistant_answers = interaction["assistant_answers"]

            print(f"""ID_string_in prompt.txt = {index+1}\n\n""")
            iter_count_queries = 0
            for query, assistant in zip(human_queries, assistant_answers):
                print(f"""Iteration_in_text:{iter_count_queries+1}\n\n""")
                print(f"""Query: {query}\n\n Assistant_template:{assistant}\n\n""")
                iter_count_queries += 1
            print(
                """================================================================================================================================"""
            )
