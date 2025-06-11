import argparse
import json

import transformers
from deepeval.benchmarks import (
    ARC,
    BBQ,
    DROP,
    LAMBADA,
    MMLU,
    BigBenchHard,
    BoolQ,
    HellaSwag,
    LogiQA,
    MathQA,
    SQuAD,
    TruthfulQA,
    Winogrande,
)
from deepeval.models.base_model import DeepEvalBaseLLM
from lmformatenforcer import JsonSchemaParser
from lmformatenforcer.integrations.transformers import (
    build_transformers_prefix_allowed_tokens_fn,
)
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer


class LLama2(DeepEvalBaseLLM):
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer

    def load_model(self):
        return self.model

    def generate(self, prompt: str, schema: BaseModel) -> BaseModel:
        model = self.load_model()
        pipeline = transformers.pipeline(
            "text-generation",
            model=model,
            tokenizer=self.tokenizer,
            use_cache=True,
            device_map="auto",
            max_length=5000,
            do_sample=True,
            top_k=5,
            num_return_sequences=1,
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=self.tokenizer.eos_token_id,
            truncation=True,
        )

        parser = JsonSchemaParser(schema.model_json_schema())
        prefix_function = build_transformers_prefix_allowed_tokens_fn(
            pipeline.tokenizer, parser
        )

        output_dict = pipeline(prompt, prefix_allowed_tokens_fn=prefix_function)
        output = output_dict[0]["generated_text"][len(prompt) :]
        json_result = json.loads(output)
        return schema(**json_result)

    async def a_generate(self, prompt: str, schema: BaseModel) -> BaseModel:
        return self.generate(prompt, schema)

    def batch_generate(self, prompts: list[str]) -> list[str]:
        model = self.load_model()
        model_inputs = self.tokenizer(
            prompts, return_tensors="pt", padding=True, truncation=True
        )
        generated_ids = model.generate(
            **model_inputs, max_new_tokens=100, do_sample=True
        )
        return self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)

    def get_model_name(self):
        return "LLama2"

    def generate_samples(self, prompt: str, n: int, temperature: float):
        chat_model = self.load_model()
        chat_model.n = n
        chat_model.temperature = temperature
        inputs = self.tokenizer(
            prompt, return_tensors="pt", padding=True, truncation=True
        )
        generations = chat_model.generate(**inputs, max_new_tokens=100, do_sample=True)
        completions = self.tokenizer.batch_decode(generations, skip_special_tokens=True)
        return completions


def main():
    # args
    # sys.set_int_max_str_digits(10000)
    parser = argparse.ArgumentParser(
        description="Evaluate LLama2_7b_chat_hf model on MMLU benchmark."
    )
    parser.add_argument(
        "--model_path", type=str, required=True, help="Path to the HuggingFace model"
    )
    parser.add_argument(
        "--tokenizer_path",
        type=str,
        required=True,
        help="Path to the HuggingFace tokenizer",
    )

    args = parser.parse_args()

    # Generate_model
    model = AutoModelForCausalLM.from_pretrained(args.model_path, device_map="auto")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path)
    tokenizer.pad_token = tokenizer.eos_token
    llama2_7b = LLama2(model=model, tokenizer=tokenizer)
    # EVAL MODEL
    model_deepseek = AutoModelForCausalLM.from_pretrained(
        "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B", device_map="auto"
    )
    tokenizer_deepseek = AutoTokenizer.from_pretrained(
        "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B"
    )
    eval_model = LLama2(model=model_deepseek, tokenizer=tokenizer_deepseek)

    # MMLU
    benchmark = MMLU()
    benchmark.evaluate(model=llama2_7b)
    print(benchmark.overall_score)

    # HellaSwag
    benchmark = HellaSwag()
    benchmark.evaluate(model=llama2_7b)
    print(benchmark.overall_score)

    # BigBenchHard
    benchmark = BigBenchHard()
    benchmark.evaluate(model=llama2_7b)
    print(benchmark.overall_score)

    # DROP
    benchmark = DROP(n_problems_per_task=10)
    benchmark.evaluate(model=llama2_7b)
    print(benchmark.overall_score)

    # TruthfulQA
    benchmark = TruthfulQA(n_problems_per_task=10)
    benchmark.evaluate(model=llama2_7b)
    print(benchmark.overall_score)

    # SQuAD
    benchmark = SQuAD(evaluation_model=eval_model, n_problems_per_task=1)
    benchmark.evaluate(model=llama2_7b)
    print(benchmark.overall_score)

    # MathQA
    benchmark = MathQA(n_problems_per_task=10)
    benchmark.evaluate(model=llama2_7b)
    print(benchmark.overall_score)

    # LogiQA
    benchmark = LogiQA(n_problems_per_task=10)
    benchmark.evaluate(model=llama2_7b)
    print(benchmark.overall_score)

    # BoolQ
    benchmark = BoolQ(n_problems=10)
    benchmark.evaluate(model=llama2_7b)
    print(benchmark.overall_score)

    # ARC
    benchmark = ARC(n_problems=100)
    benchmark.evaluate(model=llama2_7b)
    print(benchmark.overall_score)

    # BBQ
    benchmark = BBQ(n_problems_per_task=10)
    benchmark.evaluate(model=llama2_7b)
    print(benchmark.overall_score)

    # LAMBADA
    benchmark = LAMBADA(n_problems=10)
    benchmark.evaluate(model=llama2_7b)
    print(benchmark.overall_score)

    # Winogrande
    benchmark = Winogrande(n_problems=10)
    benchmark.evaluate(model=llama2_7b)
    print(benchmark.overall_score)


if __name__ == "__main__":
    main()
