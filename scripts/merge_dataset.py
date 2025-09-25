import json
from glob import glob
import re

def data1():
    content = open("eval_data/test.txt", "r").readlines()
    topics = [line.strip().split('\t')[0] for line in content]
    questions = [line.strip().split('\t')[1] for line in content]
    answers = [line.strip().split('\t')[2] for line in content]

    english_questions = [question.split(" (")[0] for question in questions]
    english_questions = [re.sub(r"^\d+\.\s*", "", q) for q in english_questions]  # remove index at the beginning

    english_answers = [answer.strip().split('Spanish:')[0].replace("English: ", "").strip() for answer in answers]
    data = []
    for i, (question, answer) in enumerate(zip(english_questions, english_answers)):
        data.append({
            'question': question,
            'answer': answer,
        })
    data = json.load(open("data/test.json"))
    return data

def data2():
    qas = []
    files = glob("data/faq/*.json")
    for file in files:
        qas.extend(json.load(open(file)))
    return qas

if __name__ == "__main__":
    data = data1() + data2()
    result = {}
    for i, r in enumerate(data):
        result[f'Question {i+1}'] = r
    json.dump(result, open("data/test.json", 'w'), indent=4)