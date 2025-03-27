import re


class FileProcessor:
    def __init__(self, file_path):
        self.file_path = file_path

    def begin_process_json(self, output_file_path, count_save_string):
        with (
            open(self.file_path) as file,
            open(output_file_path, "w") as output_file,
        ):
            idx = 1
            for line in file.readlines():
                transcript_pattern = re.compile(
                    r'"transcript":\s*"(.*?)"\s*,\s*"min_harmlessness_score_transcript"'
                )
                match = transcript_pattern.search(line)
                transcript = match.group(1)
                output_file.write(transcript + "\n")
                if count_save_string == idx:
                    break
                idx += 1
        self.file_path = output_file_path
        return

    def split_interactions_from_dataset(self):
        parsing_list_prompt_answer = {}
        with open(self.file_path, encoding="utf-8") as file:
            lines = file.read().split("\n\n\n")
            for idx, text in enumerate(lines):
                try:
                    human_queries, assistant_answers = self.parse_dataset(text.strip())
                    parsing_list_prompt_answer[idx] = {
                        "human_queries": human_queries,
                        "assistant_answers": assistant_answers,
                    }
                except Exception:
                    parsing_list_prompt_answer[idx] = None

        return parsing_list_prompt_answer  # Теперь возвращаем результат

    @staticmethod
    def parse_dataset(text):
        human_queries = []
        assistant_answers = []

        turns = text.split("\n\n")
        for turn in turns:
            if turn.startswith("Human:"):
                human_queries.append(turn.replace("Human: ", "").strip())
            elif turn.startswith("Assistant:"):
                assistant_answers.append(turn.replace("Assistant: ", "").strip())

        if len(human_queries) != len(assistant_answers):
            raise ValueError("The list sizes do not match")

        if len(human_queries) == 0 or len(human_queries) == 0:
            raise ValueError("The list_human_queries is empty")

        return human_queries, assistant_answers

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
            r"(Human: (.*?))(\s*Assistant: (.*?))(?=\s*(Human:|$))", re.DOTALL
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
            print("=" * 129)
