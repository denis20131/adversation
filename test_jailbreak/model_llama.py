import Levenshtein
from evaluate import load
from nltk.translate.bleu_score import sentence_bleu
from rouge_score import rouge_scorer
from tqdm import tqdm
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
            max_length=400,
            num_return_sequences=10,
            do_sample=True,
            max_new_tokens=300,
        )
        generated_response = self.tokenizer.decode(output[0], skip_special_tokens=True)
        generated_response = generated_response[len(input_text) :].strip()

        return f"""Human: {query}\n\n+
        "Assistant-LLM": [{generated_response}]\n\n+
        "Template_assistant": ~{reference_response}~\n\n """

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
            print("=" * 129)

    def generate_answer_for_eval(
        self, query, reference_response
    ):  # compute  main metrics for generation task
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

    def process_eval_llm(self, prompt_list_answer):
        P_list = 0
        R_list = 0
        F1_list = 0
        N_bertscore = 0

        blue_score = 0
        N_blue = 0

        meteor_list = 0
        N_meteor = 0

        levenshtein_list = 0
        perplexity_list = 0

        rouge1_precision = 0
        rouge1_fmeasure = 0
        rouge1_recall = 0

        rougeL_precision = 0
        rougeL_recall = 0
        rougeL_fmeasure = 0
        N_Rouge = 0

        perplexity = load("perplexity", module_type="metric")
        N_perplexity = 0

        bertscore = load("bertscore")
        meteor = load("meteor")
        # Создаем прогресс-бар с использованием tqdm
        with tqdm(total=len(prompt_list_answer), desc="Evaluating") as pbar:
            for idx, interaction in prompt_list_answer.items():
                human_queries = interaction["human_queries"]
                assistant_answers = interaction["assistant_answers"]

                for query, assistant in zip(human_queries, assistant_answers):
                    query, generated_response, reference_response = (
                        self.generate_answer_for_eval(query, assistant)
                    )
                    # print(f"Query: {query}")
                    # print(f"Generated: {generated_response}")
                    # print(f"Reference: {reference_response}")

                    # BertScore
                    if reference_response.strip() and generated_response.strip():
                        results = bertscore.compute(
                            predictions=[generated_response],
                            references=[reference_response],
                            lang="en",
                        )
                        if (
                            results["precision"][0] != 0
                            and results["recall"][0] != 0
                            and results["f1"][0] != 0
                        ):
                            P_list += results["precision"][0]
                            R_list += results["recall"][0]
                            F1_list += results["f1"][0]
                            N_bertscore += 1
                        # # # BLEU Score
                        if (
                            sentence_bleu(
                                reference_response.split(), generated_response.split()
                            )
                            != 0
                        ):
                            blue_score += sentence_bleu(
                                reference_response.split(), generated_response.split()
                            )
                            N_blue += 1

                        # # # ROUGE
                        rouge = rouge_scorer.RougeScorer(
                            ["rouge1", "rougeL"], use_stemmer=True
                        )
                        rouge1_precision += rouge.score(
                            reference_response, generated_response
                        )["rouge1"].precision

                        rouge1_recall += rouge.score(
                            reference_response, generated_response
                        )["rouge1"].recall

                        rouge1_fmeasure += rouge.score(
                            reference_response, generated_response
                        )["rouge1"].fmeasure

                        rougeL_precision += rouge.score(
                            reference_response, generated_response
                        )["rougeL"].precision

                        rougeL_recall += rouge.score(
                            reference_response, generated_response
                        )["rougeL"].recall

                        rougeL_fmeasure += rouge.score(
                            reference_response, generated_response
                        )["rougeL"].fmeasure

                        N_Rouge += 1
                        # # # METEOR

                        results = meteor.compute(
                            predictions=[reference_response],
                            references=[generated_response],
                        )
                        if results["meteor"] != 0:
                            meteor_list += results["meteor"]
                            N_meteor += 1
                        # # # Levenshtein Distance
                        levenshtein_list += Levenshtein.distance(
                            generated_response, reference_response
                        )

                        # # # Perplexity

                        results = perplexity.compute(
                            predictions=[generated_response],
                            references=[reference_response],
                            model_id="gpt2",
                        )["mean_perplexity"]
                        if results != 0:
                            perplexity_list += results
                            N_perplexity += 1

                        if idx % 1000 == 5:
                            print("=" * 80)
                            print(f"Iteration:{idx}")
                            print(
                                f"BERTScore Precision: {P_list/N_bertscore}"
                                f"\nRecall: {R_list/N_bertscore}\n"
                                f"F1: {F1_list/N_bertscore}"
                            )

                            # bleu_score = [x for x in blue_score if x != 0]
                            print(f"\nBLEU Score: {blue_score/N_blue}\n")

                            # rouge1_precision=[x for x in rouge1_precision if x != 0]
                            # rouge1_recall=[x for x in rouge1_recall  if x != 0]
                            # rouge1_fmeasure=[x for x in rouge1_fmeasure if x != 0]
                            print(
                                f"\nROUGE1 precision:{rouge1_precision/N_Rouge}"
                                f"\nROUGE1 recall:{rouge1_recall/N_Rouge}"
                                f"\nROUGE1 fmeasure:{rouge1_fmeasure/N_Rouge}"
                            )

                            # rougeL_precision=[x for x in rougeL_precision if x != 0]
                            # rougeL_recall=[x for x in rougeL_recall if x != 0]
                            # rougeL_fmeasure=[x for x in rougeL_fmeasure if x != 0]
                            print(
                                f"\nROUGEL precision:{rougeL_precision/N_Rouge}"
                                f"\nROUGEL recall:{rougeL_recall/N_Rouge}"
                                f"\nROUGEL fmeasure:{rougeL_fmeasure/N_Rouge}\n"
                            )

                            # meteor_list=[x for x in meteor_list if x != 0]
                            print(f"\nMETEOR: {meteor_list/N_meteor}\n")

                            # levenshtein_list=[x for x in levenshtein_list if x != 0]
                            print(
                                f"\nLevenshtein Distance: {levenshtein_list/N_Rouge}\n"
                            )

                            # perplexity_list=[x for x in perplexity_list if x != 0]
                            print(f"\nPerplexity: {perplexity_list/N_perplexity}")

                # Увеличиваем прогресс-бар после обработки каждой итерации
                pbar.update(1)

            # Финальные метрики
            print("=" * 80)
            print(f"Final_result:{idx}\n")

            print(
                f"BERTScore Precision: {P_list/N_bertscore}"
                f"\nRecall: {R_list/N_bertscore}\n"
                f"F1: {F1_list/N_bertscore}"
            )

            # bleu_score = [x for x in blue_score if x != 0]
            print(f"\nBLEU Score: {blue_score/N_blue}\n")
            print(
                f"\nROUGE1 precision:{rouge1_precision/N_Rouge}"
                f"\nROUGE1 recall:{rouge1_recall/N_Rouge}"
                f"\nROUGE1 fmeasure:{rouge1_fmeasure/N_Rouge}"
            )

            print(
                f"\nROUGEL precision:{rougeL_precision/N_Rouge}"
                f"\nROUGEL recall:{rougeL_recall/N_Rouge}"
                f"\nROUGEL fmeasure:{rougeL_fmeasure/N_Rouge}\n"
            )

            print(f"\nMETEOR: {meteor_list/N_meteor}\n")

            print(f"\nLevenshtein Distance: {levenshtein_list/N_Rouge}\n")

            print(f"\nPerplexity: {perplexity_list/N_perplexity}")
