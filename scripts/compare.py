import json
import sys
sys.path.append('./')
from src.metrics import flesch_kincaid_grade, professional_language_score

base_model = "BioMistral-BioMistral-7B"
file1 = json.load(open(f'results/{base_model}.json'))
file2 = json.load(open(f'results/{base_model}_TGRPO_new.json'))

reference = json.load(open("data/test.json"))

diff = {}
for key, _ in reference.items():
    assert file1[key]['answer'] == file2[key]['answer']
    
    m1 = file1[key]['metrics']['pls'] + file1[key]['metrics']['grade']
    m2 = file2[key]['metrics']['pls'] + file2[key]['metrics']['grade']
    if 'browser' in file2[key]['prediction']:
        continue
    if file1[key]['metrics']['acc'] and file2[key]['metrics']['acc']:
        diff[key] = m1 - m2
    # diff[key] = - len(file2[key]['prediction'])
        
# topk = sorted(diff, key=diff.get, reverse=True)#[:50]
topk = diff
for k in topk:
    # k = "Question 90"
    print(k,":", file1[k]['question'])
    print("type:", reference[k]['type'])
    print("Kincaid", file1[k]['metrics']['grade'], '->', file2[k]['metrics']['grade'])
    print("Professional", file1[k]['metrics']['pls'], '->', file2[k]['metrics']['pls'])
    print("Acc", file1[k]['metrics']['acc'], '->', file2[k]['metrics']['acc'])
    print('-----------------------Answer-------------------------')
    print(file1[k]['answer'])
    print('---------------------original----------------------------')
    print(file1[k]['prediction'])
    print("jargon:")
    professional_language_score(file1[k]['prediction'], _print=True)
    print('---------------------grpo------------------------')
    print(file2[k]['prediction'])
    print("======================================================")