import argparse
from glob import glob
import os
import torch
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
from src.api import submit_to_client


from transformers import pipeline

# generator = pipeline(model="meta-llama/Llama-3.2-1B")

# Move model to GPU if available
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Text completion function
def complete_text(prompt, max_length=10, temperature=0.9, top_p=0.9):
    completed_text = generator(prompt, do_sample=False, return_full_text=False)[0]['generated_text']
    import ipdb; ipdb.set_trace()
    return completed_text


incontext_example = ""
# incontext_example = "What is an effective strategy for quitting smoking according to expert recommendations?\n\nA. Avoid considering any potential triggers or temptations\nB. Commit to a quit day, choose a method, consult a doctor, and plan for challenges\nC. Gradually increase the number of cigarettes smoked before stopping\nD. Rely solely on nicotine gum without setting a quit day\n\nSolution: B\n\n"

def ask_multiple_choice(client, model, question, doc=None):
    sys_prompt = 'You are a helpful assistant. Given a multiple choice question and a reference document (enclosed in <doc>), your task is to give the correct answer letter based on the document. The format of the output should exactly be: "[contents in the reference document that indicates the answer] [step-by-step reasoning]. Therefore, the answer is [the letter of the correct answer]". Replace contents enclosed in "[]" with specific contents. Output "I do not know" if you cannot find the answer based on the document given. Do not use your own knowledge other than what is given in the document to answer the question. That is to say, you should output "I do not know" when you cannot infer the solution from the document given even if you know the solution based on your own language.'
    prompt = ""
    if doc is not None:
        prompt += "<doc>" + doc + '</doc>\nQuestion: According to the reference, '
    prompt += question['question'][0].lower() + question['question'][1:] + '\n\n'
    for letter, answer in question['choices'].items():
        prompt += f"{letter}. {answer}\n"
    # prompt += f"Solution: {question['correct_letter']}\n"
    message = [
        {'role': 'system', 'content': sys_prompt},
        {'role': 'user', 'content': prompt}
    ]
    attempt = 0
    max_attempt = 10
    while attempt < max_attempt:
        # completion = client.completions.create(model=model, prompt=prompt + '\nSolution: ').choices[0].text.strip().strip("*").strip()
        # completion = client.responses.create(model=model,input=message).output_text
        completion = submit_to_client(model, message)
        regexes = [
            r'answer is ([A-D])',
            r'([A-D])\.',
            r'([A-D])\s',
            r'([A-D])\s*',
        ]

        response = None
        for regex in regexes:
            regex = re.compile(regex)
            match = regex.search(completion)
            if match:
                response = match.group(1).strip().upper()
                break
        if response is not None:
            break
        else:
            if 'do not know' in completion.lower():
                response = '?'
                break
            attempt += 1
            message.append({'role': 'assistant', 'content': completion})
            message.append({'role': 'user', 'content': "Again, you should output the letter of the correct answer directly (e.g. A). Please try again. Do not output other text."})

    if attempt == max_attempt:
        import ipdb; ipdb.set_trace()
        print('fail')
        success = False
    else:
        success = True
    # print(response)
        # response = client.responses.create(
        #         model=model,
        #         input=message
        # ).output_text
        # if response:
        #     break
    # if len(response) > 1:
    #     response = response[0]
    
    return success, response == question['correct_letter']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('file', type=str)
    parser.add_argument('--model', type=str, default='gpt-4o-mini')
    parser.add_argument('--doc', type=str, default='prediction')

    args = parser.parse_args()

    critic_model = args.model
    if critic_model == 'gpt-4o-mini':
        suffix = '4o'
    elif critic_model == 'gpt-4.1-mini':
        suffix = '41'
    else:
        suffix = '4o'

    reference = json.load(open("data/test.json"))

    total = {"suggestion": 0, "fact": 0, "definition": 0, "rationale": 0}
    count = {"suggestion": 0, "fact": 0, "definition": 0, "rationale": 0}
    baseline = {"suggestion": 0.86164, "fact": 0.73964, "definition": 0.83582, "rationale": 0.73913}
    repetition = 1
    for _ in trange(repetition):
        multiple_choice_questions = json.load(open(f'data/multiple_choice_{suffix}.json', 'r'))
        prediction = json.load(open(args.file, 'r'))
        it = tqdm(multiple_choice_questions.items()) if repetition == 1 else multiple_choice_questions.items()
        for key, question in it:
            if args.doc == 'none':
                doc = "Apples are sweet."
            else:
                doc = prediction[key][args.doc]
            success, correct = ask_multiple_choice(None, args.model, question, doc)
            if not success:
                continue
            if 'metrics' not in prediction[key]:
                prediction[key]['metrics'] = {}
            prediction[key]['metrics']['acc'] = correct
            total[reference[key]['type']] += correct
            count[reference[key]['type']] += success
            json.dump(prediction, open(args.file, 'w'), indent=4)

    for key, value in total.items():
        acc = value / count[key]
        base = baseline[key]
        print(key, acc)
        # print(key, (acc - base) / (1-base))

    

if __name__ == "__main__":
    main()
