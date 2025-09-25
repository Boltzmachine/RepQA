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
from acc_eval import ask_multiple_choice
from collections import defaultdict
import sys
sys.path.append('./')

client = OpenAI(
    api_key=os.environ.get("OPENAI_API_KEY"),
)

sys_prompt = 'You are a helpful assistant. Given the reference, which is a QA pair, your task is to create a multiple-choice question with one correct answer and three distractors based on the reference QA. Write the question as if it stands alone, without any indication that it was derived from a specific reference. For example, phrases like "according to the reference" are not allowed in your created question. The distractors should be as plausible as possible but either 1) incorrect or 2) correct but cannot be inferred from the reference. Format your output exactly as: "Q: {question}\nA. {correct_answer}\nB. {distractor1}\nC. {distractor2}... (possibly other options)\nSolution: {the letter of the correct answer}". Do not include any text that is not part of the question in any round of the conversation. Your question should be as difficult as possible. Distractors that are obviously wrong should not be considered.'


def analyze_response(text, shuffle=True):
    pattern = re.compile(
        r"Q:\s*(?P<question>.*?)\n"                       # Match the question
        r"(?P<choices>(?:[A-Z]\.\s.*?\n)+)"               # Match all choices (A. ..., B. ..., etc.)
        r"Solution:\s*(?P<solution>[A-Z])",               # Match the solution letter
        re.DOTALL                                          # Enable matching across lines
    )

    match = pattern.match(text.strip())
    if not match:
        raise ValueError("Input does not match the required format")

    question = match.group('question').strip()
    correct_letter = match.group('solution').strip()

    choices_raw = match.group('choices').strip().split('\n')
    choices = {}
    for choice in choices_raw:
        if len(choice) == 0:
            continue
        letter, content = choice[:2], choice[2:]
        assert letter[1] == '.'
        assert letter[0] in string.ascii_uppercase
        letter = letter[0]
        choices[letter.strip()] = content.strip()

    if shuffle:
        new_letters = list(choices.keys())
        np.random.shuffle(new_letters)
        mapping = {letter: new_letter for letter, new_letter in zip(choices.keys(), new_letters)}
        choices = {new_letter: choices[letter] for letter, new_letter in mapping.items()}
        choices = dict(sorted(choices.items(), key=lambda x: x[0]))
        correct_letter = mapping[correct_letter]

    return {
        'question': question,
        'choices': choices,
        'correct_letter': correct_letter,
    }



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='gpt-4.1')
    parser.add_argument('--fix', default=False, action='store_true')
    args = parser.parse_args()

    results = json.load(open('data/test.json'))

    critic_model = 'gpt-4.1-mini'
    if critic_model == 'gpt-4o-mini':
        suffix = '4o'
    elif critic_model == 'gpt-4.1-mini':
        suffix = '41'
    else:
        raise

    avg_attempt = 0
    n_easy = 0
    n_hard = 0
    count = 0
    if args.fix:
        fails = json.load(open(f"data/fails_{suffix}.json"))
        multiple_choice_questions = json.load(open(f"data/multiple_choice_{suffix}.json"))
        pbar = tqdm({k: results[k] for k in fails.keys()}.items())
        fails = {}
        json.dump(fails, open(f'data/fails_{suffix}.json', 'w'), indent=4)
    else:
        fails = {}
        multiple_choice_questions = {}
        pbar = tqdm(results.items(), total=len(results))
    attempt_stats = defaultdict(int)
    for qid, qa in pbar:
        if 'Question' not in qid:
            continue
        count += 1
        multiple_choice_questions[qid] = {}
        
        prompt = f"Question: {qa['question']}\nAnswer: {qa['answer']}"
        message = [
            {'role': 'system', 'content': sys_prompt},
            {'role': 'user', 'content': prompt}
        ]
        
        attempt = 0
        while attempt < 10:
            response = client.responses.create(
                    model=args.model,
                    input=message
            ).output_text
            message.append({
                "role": 'assistant', 'content': response
            })
            
            try:
                structured_response = analyze_response(response)
            except:
                import ipdb; ipdb.set_trace()
            multiple_choice_questions[qid]['question'] = structured_response['question']
            multiple_choice_questions[qid]['choices'] = structured_response['choices']
            multiple_choice_questions[qid]['correct_letter'] = structured_response['correct_letter']
            multiple_choice_questions[qid]['document'] = qa['answer']

            _, correct_wo = ask_multiple_choice(client, critic_model, multiple_choice_questions[qid], doc="Apples are healthy.")
            _, correct_w = ask_multiple_choice(client, critic_model, multiple_choice_questions[qid], doc=qa['answer'])
            attempt += 1

            if correct_w and (not correct_wo):
                break

            if correct_wo:
                n_easy += 1
                prompt2 = "It is too easy. One can answer it without the reference. Try to come up with a different question or make the distractors more plausible."
                if 'easy' in message[-2]['content']:
                    prompt2 = "Again, i" + prompt2[1:]
                message.append({
                    "role": "user", "content": prompt2
                })
            
            if not correct_w:
                n_hard += 1
                prompt2 = "It is too hard. One cannot answer it even with a correct reference. Try to come up with a different question or make the distractors less plausible."
                if 'hard' in message[-2]['content']:
                    prompt2 = "Again, i" + prompt2[1:]
                message.append({
                    "role": "user", "content": prompt2
                })
            

        if attempt >= 10:
            fails[qid] = message
            json.dump(fails, open(f'data/fails_{suffix}.json', 'w'), indent=4)

        attempt_stats[attempt] += 1
        avg_attempt += attempt
        pbar.set_description(f"attempt:{avg_attempt / count:.2f}|easy:{n_easy / count:.2f}|hard:{n_hard / count:.2f}")
        json.dump(multiple_choice_questions, open(f'data/multiple_choice_{suffix}.json', 'w'), indent=4)
    print(attempt_stats)
        


if __name__ == "__main__":
    main()
