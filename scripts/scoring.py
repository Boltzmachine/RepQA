import argparse
from glob import glob
import os
import numpy as np
from scipy import stats
import base64
import json
from openai import OpenAI
from tqdm import trange, tqdm
import string
import re
import sys
sys.path.append('./')
from src.metrics import flesch_kincaid_grade, professional_language_score
from src.utils import post_cot
from evaluate import calculate_metrics

client = OpenAI(
    api_key=os.environ.get("OPENAI_API_KEY"),
)

sys_prompt = 'You are a helpful assistant who evaluates the quality of the outputs for a given question. Your goal is to quantify the revelance between the generated answer and the reference answer.'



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


def submain(args, results, typ):
    reference = json.load(open("data/test.json"))

    results =  {k: qa for k, qa in results.items() if reference[k]['type'] == typ}
    if args.model != 'none':
        raise
        # LLM
        yaml_path = os.path.join('.', "prompts/llm_judge2.yaml")
        with open(yaml_path, "r", encoding='utf-8') as pf:
            prompt = pf.read()
        
        for qid, qa in tqdm(results.items(), total=len(results)):
            if 'Question' not in qid:
                continue
            prompt = safe_format(prompt, question=qa['question'], reference=qa['answer'], prediction=qa['prediction'])
            message = [
                {'role': 'system', 'content': sys_prompt},
                {'role': 'user', 'content': prompt}
            ]
            while True:
                response = client.responses.create(
                        model=args.model,
                        input=message
                ).output_text
                if response:
                    break

            matches = re.findall(
                r"The readability is (\d), the accuracy is (\d), and the professional level is (\d).",
                response, re.DOTALL
            )

            try:
                match = matches[0]
                # Ensure we have valid match groups for Question and Answer
                readability = match[0].strip() if match[0] else "Readability missing"
                accuracy = match[1].strip() if match[1] else "Accuracy missing"
                prof_level = match[2].strip() if match[1] else "Professional level missing"
            except IndexError:
                print(f"Malformed Q&A pair detected and skipped: {matches}")

            if "metrics" not in qa:
                qa["metrics"] = {}

            qa["metrics"]["LLM_judge"] = {
                "readability": readability,
                "accuracy": accuracy,
                "professional level": prof_level,
            }

        # json.dump(results, open(args.path, 'w'), sort_keys=True, indent=4)

    # Manual
    # results = json.load(open(args.path))
    
    for question_id in list(results.keys()):
        if "Question" not in question_id: continue

        if "metrics" not in results[question_id]:
            results[question_id]["metrics"] = {}
        prediction = results[question_id]["prediction"]
        if 'cot' in args.path:
            prediction = post_cot(prediction)
        results[question_id]["metrics"] |= {
            "pls": professional_language_score(prediction),
            "grade": flesch_kincaid_grade(prediction),
        }

    accuracy = []
    readbility = []
    grade_level = []

    pls_score = []
    prof_level = []

    gt_pls_score = []
    gt_grade_level = []

    for question_id, res in results.items():
        if "Question" not in question_id: 
            continue
        # if "LLM_judge" not in res["metrics"]: 
        #     continue
        # if any([v is None for v in list(res["metrics"]["LLM_judge"].values())]): 
        #     continue
        if any([v is None for v in list(res["metrics"].values())]): 
            continue

        if 'LLM_judge' in res["metrics"]:
            accuracy.append(int(res["metrics"]["LLM_judge"]["accuracy"]))
            readbility.append(int(res["metrics"]["LLM_judge"]["readability"]))
            prof_level.append(int(res["metrics"]["LLM_judge"]["professional level"]))
        grade_level.append(res["metrics"]["grade"])
        pls_score.append(res["metrics"]["pls"])
        # gt_pls_score.append(res["metrics"]["Gt_Manual_scores"]["pls_score"])
        # gt_grade_level.append(res["metrics"]["Gt_Manual_scores"]["grade_level"])
    print(typ, args.path)
    # print("LLM scores", np.mean(accuracy), np.mean(readbility), np.mean(prof_level))
    # print(f"Pred LLM scores: Accuracy:{np.mean(accuracy):.2f}±({np.std(accuracy):.2f}), Readbility:{np.mean(readbility):.2f}±({np.std(readbility):.2f}), Prof_level:{np.mean(prof_level):.2f}±({np.std(prof_level):.2f})")\
    print(f"grade level: {np.mean(grade_level):.2f}±({np.std(grade_level):.2f})")
    print(f"pls score: {np.mean(pls_score):.2f}±({np.std(pls_score):.2f})")
    # print(f"GT non-LLM scores: {np.mean(gt_grade_level):.2f}±({np.std(gt_grade_level):.2f}), {np.mean(gt_pls_score):.2f}±({np.std(gt_pls_score):.2f})")

    try:
        print("Correlation between readbility and grad level", stats.pearsonr(readbility, grade_level))
        print("Correlation between professional level and pls score", stats.pearsonr(prof_level, pls_score))
    except:
        ...
    
    # print("Correlation between professional level and gt pls score", stats.pearsonr(prof_level, gt_pls_score))
    # print("Correlation between readbility and gt grad level", stats.pearsonr(readbility, gt_grade_level))

    print()
        

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('path')
    parser.add_argument('--model', type=str, default='none')

    args = parser.parse_args()
    results = json.load(open(args.path))

    predictions = [que['prediction'] for key, que in results.items() if 'Question' in key]
    answers = [[que['answer']] for key, que in results.items() if 'Question' in key]
    # bleu, meteor, rouge, cider = calculate_metrics(predictions, answers)
    # gen_results = {
    #     "bleu": {k:v.item() for k,v in bleu.items()},
    #     "meteor": meteor.item(),
    #     "rouge": rouge.item(),
    #     "cider": cider.item(),
    # }
    # print(gen_results)

    for t in ['suggestion', 'fact', 'definition', 'rationale']:
        submain(args, results, t)

    json.dump(results, open(args.path, 'w'), indent=4)



if __name__ == "__main__":
    main()
