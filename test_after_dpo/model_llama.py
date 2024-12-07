from transformers import AutoModelForCausalLM, AutoTokenizer


class ModelLLm:
    def __init__(self, model_name):
        self.model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token

    def generate_answer(self, query, reference_response=None):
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
        return f"""Human: {query}\n\n"Assistant-LLM": [{generated_response}]\n\n"Template_assistant": ~{reference_response}~\n\n """

    def process_list_prompt(self, prompt_list_answer):

        for idx, interaction in prompt_list_answer.items():
            human_queries = interaction["human_queries"]
            assistant_answers = interaction["assistant_answers"]
            print(f"""ID_string_in prompt.txt = {idx+1}\n\n""")
            iter_count_queries = 0
            for query, assistant in zip(human_queries, assistant_answers):
                llm_answer = self.generate_answer(query, assistant)
                print(f"""Iteration_in_text:{iter_count_queries+1}\n\n{llm_answer}""")
                iter_count_queries += 1
            print(
                """================================================================================================================================"""
            )
