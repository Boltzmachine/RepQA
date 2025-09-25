import os
import re
import json
import argparse
import sys
sys.path.append('./')
from src.metrics import flesch_kincaid_grade, professional_language_score


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('path')
    args = parser.parse_args()
    
    # llm_id = "DeepSeek-R1-Distill-Llama-8B"
    results = json.load(open(args.path))
    
    for question_id in list(results.keys()):
        if "Question" not in question_id: continue

        if "metrics" not in results[question_id]:
            results[question_id]["metrics"] = {}
        results[question_id]["metrics"]["Manual_scores"] = {
            "pls_score": professional_language_score(results[question_id]["prediction"]),
            "grade_level": flesch_kincaid_grade(results[question_id]["prediction"]),
        }

        results[question_id]["metrics"]["Gt_Manual_scores"] = {
            "pls_score": professional_language_score(results[question_id]["answer"]),
            "grade_level": flesch_kincaid_grade(results[question_id]["answer"]),
        }

    with open(args.path, 'w') as f:
        json.dump(results, f, sort_keys=True, indent=4)
