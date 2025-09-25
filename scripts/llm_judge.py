import os
import argparse
import re
import json
import string
from tqdm import tqdm
from vllm import LLM, SamplingParams

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
#os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"


class SafeFormatter(string.Formatter):
    def get_value(self, key, args, kwargs):
        if isinstance(key, str):
            return kwargs.get(key, "{" + key + "}")
        else:
            return super().get_value(key, args, kwargs)

    def parse(self, format_string):
        try:
            return super().parse(format_string)
        except ValueError:
            return [(format_string, None, None, None)]


def safe_format(format_string, *args, **kwargs):
    formatter = SafeFormatter()
    return formatter.format(format_string, *args, **kwargs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('path')
    args = parser.parse_args()

    llm = LLM(
        download_dir=os.path.join("scripts/vllm_cache"),
        model="hugging-quants/Meta-Llama-3.1-70B-Instruct-GPTQ-INT4",
        gpu_memory_utilization=0.9,
        dtype="bfloat16",
        tensor_parallel_size=2,
        enforce_eager=True,
        max_model_len=4096,
    )
    sampling_params = SamplingParams(max_tokens=1000, temperature=0.35, top_p=0.9, top_k=35)

    results = json.load(open(args.path))

    yaml_path = os.path.join(root_path, "prompts/llm_judge.yaml")
    with open(yaml_path, "r", encoding='utf-8') as pf:
        prompt = pf.read()

    question_ids = [question_id for question_id in list(results.keys()) if "Question" in question_id]
    prompts_second = {
        question_id: safe_format(prompt, question=results[question_id]['question'], reference=results[question_id]['answer'], prediction=results[question_id]['prediction']) for question_id in question_ids
    }

    batch_size = 20
    for ind, i in tqdm(enumerate(range(0, len(question_ids), batch_size))):
        end = min(len(question_ids), i + batch_size)

        batch_question_ids = [question_ids[question_id] for question_id in range(i, end)]
        batched_prompts = [prompts_second[question_id] for question_id in batch_question_ids]
        outputs = llm.generate(batched_prompts, sampling_params)

        metrics = {}
        for ind_k, out in enumerate(outputs):
            # Extract Q&A pairs using regex
            matches = re.findall(
                r"The readability is (\d), the accuracy is (\d), and the professional level is (\d).",
                out.outputs[0].text, re.DOTALL
            )

            try:
                match = matches[0]
                # Ensure we have valid match groups for Question and Answer
                readability = match[0].strip() if match[0] else "Readability missing"
                accuracy = match[1].strip() if match[1] else "Accuracy missing"
                prof_level = match[2].strip() if match[1] else "Professional level missing"
                metrics[batch_question_ids[ind_k]] = [readability, accuracy, prof_level]
            except IndexError:
                print(f"Malformed Q&A pair detected and skipped: {matches}")

        for question_id in batch_question_ids:
            if question_id not in metrics:
                continue
            if "metrics" not in results[question_id]:
                results[question_id]["metrics"] = {}
            results[question_id]["metrics"]["LLM_judge"] = {
                "readability": metrics[question_id][0],
                "accuracy": metrics[question_id][1],
                "professional level": metrics[question_id][2],
            }

    with open(args.path) as f:
        json.dump(results, f, sort_keys=True, indent=4)
