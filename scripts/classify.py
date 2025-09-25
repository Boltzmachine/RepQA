
import sys
sys.path.append('.')

from src.api import submit_to_client
import json
from tqdm import tqdm
from copy import deepcopy
import argparse

prompt = """
There are 4 types of questions based on what the user wants to ask.

1. Suggestion
Ask for a suggestion, method or guidance. For example, questions that begin with "How to…", "How can I…", "How do I…", or "What strategies/steps/measures…"

Examples:
"Should I tell my doctor I'm gay?"
"How can I quit smoking?"
"How to not gain weight when quitting smoking?"
"How many calories should I eat in a day?"
"How can I know if a food is good for my heart?"


2. Fact
Ask for facts, regulations, descriptions, or lists of characteristics.

Examples:
"What are the negative effects of smoking?"
"What are the types of diabetes?"
"What is a good blood pressure?"
"Who are some LGBTQIA+ friendly OBGYNs in New Haven…?"


3. Definition
Ask for definitions, explanations, etc.

Examples:
"What is Atrial Fibrillation?"
"What is mental health?"
"What is the Gender binary?"


4. Rationale
Ask for reasons, explanations, rationales or underlying mechanisms.

Examples:
"Why are they banning vapes?"
"I have an STD. Did my partner cheat on me?"
"Why do I get extremely tired and fall asleep after eating a meal?"


Classify the question below into one of the these types. Output the index directly. If you find it does not belong to any of them, output "unsure".
{}
"""

types = ["suggestion", "fact", "definition", "rationale"]
num_types = {key: 0 for key in ['unsure'] + types}

data = json.load(open("data/test.json"))
output = deepcopy(data)

parser = argparse.ArgumentParser()
parser.add_argument('--purge', action='store_true', default=False)
args = parser.parse_args()

for key, value in tqdm(data.items()):
    if args.purge:
        output[key].pop('type', None)
    else:
        if 'type' in value:
            num_types[output[key]['type']] += 1
            if value['type'] != 'unsure':
                continue
        response = submit_to_client("gpt-4.1", prompt.format(value['question']))
        if response[:6] == 'unsure':
            print(value['question'])
            ttype = 'unsure'
        else:
            try:
                res = int(response[0])
                ttype = types[res-1]
            except:
                import ipdb; ipdb.set_trace()
        output[key]['type'] = ttype
        num_types[ttype] += 1
    # json.dump(output, open("data/test.json", 'w'), indent=4) 

print(num_types)