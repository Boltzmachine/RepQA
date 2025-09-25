import sys
sys.path.append('.')
from src.api import submit_to_client
import os
import json
import re
from tqdm import tqdm
import argparse
from openai import OpenAI


sys_prompt0 = "You are a helpful agent to answer questions related to health."
sys_prompt = "You are a helpful agent to answer questions related to health. Please respond to questions based on credible information and use simple terms (limit medical jargon and 5th grade reading level). Answers should be short (~63 tokens) with simple sentence structure and words should be easy to understand (fewer syllables). Maintain a positive sentiment and conversational tone. "


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="gpt-3.5-turbo")
    parser.add_argument("--with_prompt", default=False, action='store_true')
    args = parser.parse_args()

    # Load the test samples 
    results = {}
    samples = json.load(open('data/test.json'))
    for question_i, sample in tqdm(samples.items()):
        if args.model == "BioMistral/BioMistral-7B":
            messages = [
                {'role': 'user', 'content': (sys_prompt if args.with_prompt else sys_prompt0) + '\n' + sample['question']},
            ]
        else:
            messages = [
                {'role': 'system', 'content': sys_prompt if args.with_prompt else sys_prompt0},
                {'role': 'user', 'content': sample['question']},
            ]
        response = submit_to_client(args.model, messages)
        results[question_i] = {
            'question': sample['question'],
            'answer': sample['answer'],
            'prediction': response,
        }
        filename = args.model.replace('/', '-')
        filename += '_prompt' if args.with_prompt else ''
        json.dump(results, open(f'results/{filename}.json', 'w'), indent=4)


if __name__ == "__main__":
    main()
