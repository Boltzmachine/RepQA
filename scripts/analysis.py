import os
import json
import numpy as np
from scipy import stats
import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('path')
    args = parser.parse_args()

    results = json.load(open(args.path))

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
        if any([v is None for v in list(res["metrics"]["Manual_scores"].values())]): 
            continue
        accuracy.append(int(res["metrics"]["LLM_judge2"]["accuracy"]))
        readbility.append(int(res["metrics"]["LLM_judge2"]["readability"]))
        prof_level.append(int(res["metrics"]["LLM_judge2"]["professional level"]))
        grade_level.append(res["metrics"]["Manual_scores"]["grade_level"])
        pls_score.append(res["metrics"]["Manual_scores"]["pls_score"])
        gt_pls_score.append(res["metrics"]["Gt_Manual_scores"]["pls_score"])
        gt_grade_level.append(res["metrics"]["Gt_Manual_scores"]["grade_level"])

    print(args.path)
    # print("LLM scores", np.mean(accuracy), np.mean(readbility), np.mean(prof_level))
    print(f"Pred LLM scores: Accuracy:{np.mean(accuracy):.2f}±({np.std(accuracy):.2f}), Readbility:{np.mean(readbility):.2f}±({np.std(readbility):.2f}), Prof_level:{np.mean(prof_level):.2f}±({np.std(prof_level):.2f})")
    print(f"Pred non-LLM scores: {np.mean(grade_level):.2f}±({np.std(grade_level):.2f}), {np.mean(pls_score):.2f}±({np.std(pls_score):.2f})")
    print(f"GT non-LLM scores: {np.mean(gt_grade_level):.2f}±({np.std(gt_grade_level):.2f}), {np.mean(gt_pls_score):.2f}±({np.std(gt_pls_score):.2f})")

    print("Correlation between readbility and grad level", stats.pearsonr(readbility, grade_level))
    print("Correlation between professional level and pls score", stats.pearsonr(prof_level, pls_score))
    
    print("Correlation between professional level and gt pls score", stats.pearsonr(prof_level, gt_pls_score))
    print("Correlation between readbility and gt grad level", stats.pearsonr(readbility, gt_grade_level))

    print()
        
