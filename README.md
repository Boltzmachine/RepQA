
## How to run
### Table 4 Experiments
Take Qwen 2.5 7B for example, first you need to launch a service by vllm.
```
vllm serve Qwen/Qwen2.5-7B-Instruct
```

And generate LLM response through
```
python scripts/agent_generate.py --model gpt-4o-mini --with_prompt
```


### Table 3 Experiments
#### Training
GRPO Training
```
python train_grpo.py token_level=false source=mixed model_id=Qwen/Qwen2.5-7B-Instruct
```

TA-GRPO Training
```
python train_grpo.py token_level=true source=mixed model_id=Qwen/Qwen2.5-7B-Instruct
```

#### Inference

Prompt
```
python train_grpo.py token_level=false source=human model_id=Qwen/Qwen2.5-7B-Instruct stage=predict out_path=path/to/output prompt=basic
```

CoT
```
python train_grpo.py token_level=false source=human model_id=Qwen/Qwen2.5-7B-Instruct stage=predict out_path=path/to/output prompt=cot
```

GRPO
```
python train_grpo.py token_level=false source=human model_id=Qwen/Qwen2.5-7B-Instruct stage=predict out_path=path/to/output checkpoint=path/to/ckpt
```


TA-GRPO
```
python train_grpo.py token_level=false source=human model_id=Qwen/Qwen2.5-7B-Instruct stage=predict out_path=path/to/output checkpoint=path/to/ckpt
```
