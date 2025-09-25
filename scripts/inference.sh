# WANDB_MODE=disabled python train_grpo.py token_level=true source=human model_id=meta-llama/Llama-3.1-8B-Instruct stage=predict out_path=results/meta-llama-Llama-3.1-8B-Instruct.json

# WANDB_MODE=disabled python train_grpo.py token_level=true source=human model_id=meta-llama/Llama-3.1-8B-Instruct stage=predict out_path=results/meta-llama-Llama-3.1-8B-Instruct_TGRPO.json checkpoint=outputs/patientllm/5cdlw1p4/checkpoints/best0.ckpt

# WANDB_MODE=disabled python train_grpo.py token_level=false source=human model_id=meta-llama/Llama-3.1-8B-Instruct stage=predict out_path=results/meta-llama-Llama-3.1-8B-Instruct_GRPO.json checkpoint=outputs/patientllm/rvrye3xh/checkpoints/best0.ckpt

# WANDB_MODE=disabled python train_grpo.py token_level=true source=human model_id=Qwen/Qwen2.5-7B-Instruct stage=predict out_path=results/Qwen-Qwen2.5-7B-Instruct.json

# WANDB_MODE=disabled python train_grpo.py token_level=true source=human model_id=Qwen/Qwen2.5-7B-Instruct stage=predict out_path=results/Qwen-Qwen2.5-7B-Instruct_TGRPO.json checkpoint=outputs/patientllm/6huvzm8u/checkpoints/best0.ckpt

# WANDB_MODE=disabled python train_grpo.py token_level=true source=human model_id=Qwen/Qwen2.5-7B-Instruct stage=predict out_path=results/Qwen-Qwen2.5-7B-Instruct_GRPO.json checkpoint=outputs/patientllm/in2m4udn/checkpoints/best0.ckpt

WANDB_MODE=disabled python train_grpo.py token_level=true source=human model_id=BioMistral/BioMistral-7B stage=predict out_path=results/BioMistral-BioMistral-7B.json

WANDB_MODE=disabled python train_grpo.py token_level=true source=human model_id=BioMistral/BioMistral-7B stage=predict out_path=results/BioMistral-BioMistral-7B_TGRPO.json checkpoint=outputs/patientllm/qxg1jcm1/checkpoints/best0.ckpt

WANDB_MODE=disabled python train_grpo.py token_level=false source=human model_id=BioMistral/BioMistral-7B stage=predict out_path=results/BioMistral-BioMistral-7B_GRPO.json checkpoint=outputs/patientllm/pswyem68/checkpoints/best0.ckpt