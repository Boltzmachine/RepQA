import torch
import torch.nn.functional as F
from lightning import LightningModule
from transformers import PretrainedConfig, PreTrainedModel
from trl.data_utils import apply_chat_template, is_conversational, maybe_apply_chat_template
from trl.import_utils import is_vllm_available
from trl.models import create_reference_model, prepare_deepspeed, unwrap_model_for_generation
from trl.trainer.grpo_config import GRPOConfig
from trl.trainer.utils import generate_model_card, get_comet_experiment_url, pad
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from transformers import GenerationConfig


def gaussian_kernel1d(kernel_size: int, sigma: float, device=None, dtype=None):
    """Creates a 1D Gaussian kernel."""
    if kernel_size % 2 == 0:
        raise ValueError(f"kernel_size must be odd, but get {kernel_size}")
    half_size = kernel_size // 2
    x = torch.arange(-half_size, half_size + 1, device=device, dtype=dtype)
    kernel = torch.exp(-0.5 * (x / sigma) ** 2)
    kernel /= kernel.sum()
    return kernel

def gaussian_blur1d(input: torch.Tensor, kernel_size: int, sigma: float):
    """Applies a 1D Gaussian blur."""
    kernel = gaussian_kernel1d(kernel_size, sigma, device=input.device, dtype=input.dtype)
    kernel = kernel.view(1, 1, -1)  # shape: (out_channels, in_channels/groups, kernel_size)
    input = input.unsqueeze(1)  # assume input is 1D, shape: (batch, channel, length)
    padding = kernel_size // 2
    blurred = F.conv1d(input, kernel, padding=padding)
    return blurred.squeeze()


def is_special_token(tokenizer, token, token_id):
    if token in tokenizer.all_special_tokens:
        return True
    
    if token_id in tokenizer.added_tokens_decoder.keys():
        return True
    
    return False


class GRPOModel(LightningModule):
    def __init__(
            self,
            model,
            lr,
            reward_funcs,
            tokenizer,
            beta=0.04,
            use_vllm=False,
            max_prompt_length=None,
            max_completion_length=256,
            num_generations=8,
            reward_processing_classes=None,
            ref_model=None,
            token_level=False,
    ):
        super().__init__()
        self.model = model
        self.lr = lr
        self.tokenizer = self.processing_class = tokenizer
        self.reward_funcs = reward_funcs
        self.use_vllm = use_vllm
        self.max_prompt_length = max_prompt_length
        self.max_completion_length = max_completion_length
        self.num_generations = num_generations
        self.generation_config = GenerationConfig(
                max_new_tokens=self.max_completion_length,
                do_sample=True,
                temperature=0.9,
                num_return_sequences=self.num_generations,
                pad_token_id=tokenizer.pad_token_id,
            )
        self.ref_model = ref_model
        self.reward_processing_classes = [None] * len(reward_funcs) if reward_processing_classes is None else reward_processing_classes
        self.beta = beta
        self.token_level = token_level


    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr)
        return optimizer

    # @profile
    def forward(self, prompt_inputs, inputs, **kwargs):
        device = prompt_inputs['input_ids'].device
        model = self.model

        prompts = [x["prompt"] for x in inputs]

        if self.max_prompt_length is not None:
            prompt_inputs["input_ids"] = prompt_inputs["input_ids"][:, -self.max_prompt_length :]
            prompt_inputs["attention_mask"] = prompt_inputs["attention_mask"][:, -self.max_prompt_length :]

        # Generate completions using either vLLM or regular generation
        if self.use_vllm:
            raise NotImplementedError
            # First, have main process load weights if needed
            if self.state.global_step != self._last_loaded_step:
                with unwrap_model_for_generation(model, self.accelerator) as unwrapped_model:
                    state_dict = unwrapped_model.state_dict()
                if self.accelerator.is_main_process:
                    llm_model = self.llm.llm_engine.model_executor.driver_worker.model_runner.model
                    llm_model.load_weights(state_dict.items())
                self._last_loaded_step = self.state.global_step

            # Generate completions using vLLM: gather all prompts and use them in a single call in the main process
            all_prompts_text = gather_object(prompts_text)
            if self.accelerator.is_main_process:
                outputs = self.llm.generate(all_prompts_text, sampling_params=self.sampling_params, use_tqdm=False)
                completion_ids = [out.token_ids for completions in outputs for out in completions.outputs]
            else:
                completion_ids = [None] * len(all_prompts_text) * self.num_generations

            # Broadcast the completions from the main process to all processes, ensuring each process receives its
            # corresponding slice.
            completion_ids = broadcast_object_list(completion_ids, from_process=0)
            process_slice = slice(
                self.accelerator.process_index * len(prompts) * self.num_generations,
                (self.accelerator.process_index + 1) * len(prompts) * self.num_generations,
            )
            completion_ids = completion_ids[process_slice]

            # Pad the completions, and concatenate them with the prompts
            completion_ids = [torch.tensor(ids, device=device) for ids in completion_ids]
            completion_ids = pad(completion_ids, padding_value=self.processing_class.pad_token_id)
            prompt_inputs_repeated = torch.repeat_interleave(prompt_inputs["input_ids"], self.num_generations, dim=0)
            prompt_completion_ids = torch.cat([prompt_inputs_repeated, completion_ids], dim=1)
        else:
            prompt_completion_ids = model.generate(
                    **prompt_inputs, generation_config=self.generation_config
                )

        prompt_length = prompt_inputs["input_ids"].size(1)
        completion_ids = prompt_completion_ids[:, prompt_length:]

        # Get the per-token log probabilities for the completions for the model and the reference model
        def get_per_token_logps(model, input_ids, num_logits_to_keep):
            # We add 1 to `num_logits_to_keep` because the last logits of the sequence is later excluded
            logits = model(input_ids, num_logits_to_keep=num_logits_to_keep + 1).logits  # (B, L, V)
            logits = logits[:, :-1, :]  # (B, L-1, V), exclude the last logit: it corresponds to the next token pred

            # Compute the log probabilities for the input tokens. Use a loop to reduce memory peak.
            per_token_logps = []
            for logits_row, input_ids_row in zip(logits, input_ids[:, -num_logits_to_keep:]):
                log_probs = logits_row.log_softmax(dim=-1)
                token_log_prob = torch.gather(log_probs, dim=1, index=input_ids_row.unsqueeze(1)).squeeze(1)
                per_token_logps.append(token_log_prob)
            return torch.stack(per_token_logps)

        num_logits_to_keep = completion_ids.size(1)  # we only need to compute the logits for the completion tokens
        per_token_logps = get_per_token_logps(model, prompt_completion_ids, num_logits_to_keep)

        with torch.inference_mode():
            if self.ref_model is not None:
                ref_per_token_logps = get_per_token_logps(self.ref_model, prompt_completion_ids, num_logits_to_keep)
            else:
                with model.disable_adapter():
                    ref_per_token_logps = get_per_token_logps(model, prompt_completion_ids, num_logits_to_keep)

        # Compute the KL divergence between the model and the reference model
        per_token_kl = torch.exp(torch.clamp(ref_per_token_logps - per_token_logps, max=5)) - (ref_per_token_logps - per_token_logps) - 1

        # Mask everything after the first EOS token
        is_eos = completion_ids == self.processing_class.eos_token_id
        eos_idx = torch.full((is_eos.size(0),), is_eos.size(1), dtype=torch.long, device=device)
        eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]
        sequence_indices = torch.arange(is_eos.size(1), device=device).expand(is_eos.size(0), -1)
        completion_mask = (sequence_indices <= eos_idx.unsqueeze(1)).int()

        # Decode the generated completions
        completions = self.processing_class.batch_decode(completion_ids, skip_special_tokens=True)
        if is_conversational(inputs[0]):
            completions = [[{"role": "assistant", "content": completion}] for completion in completions]

        # Compute the rewards
        prompts = [prompt for prompt in prompts for _ in range(self.num_generations)]
        if True:
            if self.token_level:
                offset_mapping = torch.zeros(completion_ids.size(0), completion_ids.size(1), 2, device=device, dtype=torch.long)
                for b, _ in enumerate(completion_ids):
                    completion = completions[b]
                    completion_tokens = self.processing_class.convert_ids_to_tokens(completion_ids[b])
                    
                    cursor = 0
                    token_buffer = []
                    i_token = 0
                    while i_token < len(completion_tokens):
                        token = completion_tokens[i_token]
                        token_buffer.append(token)
                        if len(token_buffer) == 1 and is_special_token(self.processing_class, token, completion_ids[b,i_token].item()):
                            i_token += 1
                            # token_buffer = []
                            continue

                        token_text = self.processing_class.convert_tokens_to_string(token_buffer).strip()
                        # if not token_text:
                        #     i_token += 1
                            # token_buffer = []
                            # continue

                        # Skip whitespace in decoded_text to find next token start accurately
                        while cursor < len(completion) and completion[cursor].isspace():
                            cursor += 1

                        # Check if decoded_text starting from cursor matches token_text
                        if completion[cursor: cursor + len(token_text)] == token_text:
                            start = cursor
                            end = cursor + len(token_text)
                            for j in range(i_token - len(token_buffer) + 1, i_token + 1):
                                offset_mapping[b, j] = torch.tensor([start, end])
                            cursor = end  # Update cursor to the end of the matched token
                        else:
                            i_token += 1
                            continue
                            

                        i_token += 1
                        token_buffer = []

                # encoding = self.processing_class(completions, add_special_tokens=False, padding=True, return_tensors="pt", return_offsets_mapping=True, max_length=self.max_completion_length-1, truncation=True)
                # try:
                #     assert (encoding['input_ids'].to(device) == completion_ids[:, :-1]).all()
                # except:
                #     import ipdb; ipdb.set_trace()

            sep_reward = False
            # token_masks = []
            if sep_reward:
                advantages_per_func = torch.zeros(len(prompts),  completion_ids.size(1), len(self.reward_funcs), device=device)
                rewards_per_func = torch.zeros(len(prompts), len(self.reward_funcs), device=device)
            else:
                rewards_per_func = torch.zeros(len(prompts), len(self.reward_funcs), completion_ids.size(1), device=device)
            reward_per_func = {}
            for i, (reward_func, reward_processing_class) in enumerate(
                zip(self.reward_funcs, self.reward_processing_classes)
            ):

                if isinstance(reward_func, PreTrainedModel):
                    raise
                    if is_conversational(inputs[0]):
                        messages = [{"messages": p + c} for p, c in zip(prompts, completions)]
                        texts = [apply_chat_template(x, reward_processing_class)["text"] for x in messages]
                    else:
                        texts = [p + c for p, c in zip(prompts, completions)]
                    reward_inputs = reward_processing_class(
                        texts, return_tensors="pt", padding=True, padding_side="right", add_special_tokens=False
                    )
                    with torch.inference_mode():
                        rewards_per_func[:, i] = reward_func(**reward_inputs).logits[:, 0]  # Shape (B*G,)
                else:
                    reward_func_name = reward_func.__name__
                    # Repeat all input columns (but "prompt" and "completion") to match the number of generations
                    reward_kwargs = {key: [] for key in inputs[0].keys() if key not in ["prompt", "completion"]}
                    for key in reward_kwargs:
                        for example in inputs:
                            # Repeat each value in the column for `num_generations` times
                            reward_kwargs[key].extend([example[key]] * self.num_generations)
                    questions = kwargs['question'] * (len(prompts) // len(kwargs['question']))
                    answers = kwargs['answer'] * (len(prompts) // len(kwargs['answer']))
                    output_reward_func = reward_func(prompts=prompts, completions=completions, questions=questions, answers=answers, return_charmaps=self.token_level, **reward_kwargs)
                    if isinstance(output_reward_func, tuple):
                        output_reward_func, charmaps = output_reward_func
                        token_mask = torch.zeros_like(completion_ids, dtype=torch.bool, device=device) # (B*G, L)
                        token_weight = torch.ones_like(completion_ids, dtype=torch.float32, device=device) # (B*G, L)
                        for b, charmap in enumerate(charmaps):
                            # token_mapping = torch.cat([offset_mapping[b], offset_mapping.new_zeros(1, 2)], dim=0).to(device)
                            token_mapping = offset_mapping[b].clone()
                            for char in charmap:
                                if len(char) == 3:
                                    start, end, weight = char
                                elif len(char) == 2:
                                    start, end = char
                                    weight = 3
                                overlap = (token_mapping[:, 0] < end) & (token_mapping[:, 1]-1 >= start)
                                # token_mask[b] = token_mask[b] | overlap
                                token_weight[b] = token_weight[b].masked_fill(overlap, weight)
                    else:
                        token_mask = torch.ones_like(completion_ids, dtype=torch.bool, device=device) # (B*G, L)
                        token_weight = torch.ones_like(completion_ids, dtype=torch.float32, device=device) # (B*G, L)
                # token_masks.append(token_mask)
                # token_weights.append(token_weight)
                if sep_reward:
                    rewards_per_func[:, i] = torch.tensor(output_reward_func, dtype=torch.float32, device=device)
                    reward_per_func[reward_func_name] = rewards_per_func[:, i].mean().item()

                    rewards = torch.tensor(output_reward_func, dtype=torch.float32, device=device).unsqueeze(-1).expand(-1, completion_ids.size(1)) # (B*G, L)

                    mean_grouped_rewards = rewards.view(-1, self.num_generations, completion_ids.size(1)).mean(dim=1) # (B, G, L) -> (B, L) 
                    std_grouped_rewards = rewards.view(-1, self.num_generations, completion_ids.size(1)).std(dim=1)

                    # Normalize the rewards to compute the advantages
                    mean_grouped_rewards = mean_grouped_rewards.repeat_interleave(self.num_generations, dim=0) # (B*G, L)
                    std_grouped_rewards = std_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
                    advantages = (rewards - mean_grouped_rewards) / (std_grouped_rewards + 1e-4)
                    advantages = advantages * token_mask.float()

                    advantages_per_func[:, :, i] = advantages
                else:
                    reward_per_func[reward_func_name] = (torch.sum(torch.tensor(output_reward_func)) / (1e-8 + len(output_reward_func))).item()
                    rewards_all_token = torch.tensor(output_reward_func, dtype=torch.float32, device=device).unsqueeze(-1).expand(-1, completion_ids.size(1))# * completion_mask
                    # token_weight = (token_mask * 2 + 1)# * completion_mask
                    token_weight = token_weight / (1e-8 + token_weight.sum(1, keepdim=True))
                    rewards_all_token = token_weight * rewards_all_token.sum(1, keepdim=True)
                    
                    # rewards_all_token = rewards_all_token * token_mask.float()
                    # if reward_func.__name__ == 'reward_professional_language_score':
                    #     rewards_all_token_unnorm = gaussian_blur1d(rewards_all_token, 7, 1)
                    #     rewards_all_token = rewards_all_token_unnorm * rewards_all_token.min(1, keepdim=True)[0] / (1e-8 + rewards_all_token_unnorm.min(1, keepdim=True)[0])
                    rewards_per_func[:, i] =  rewards_all_token# (B*G, R, L)
            # token_masks = torch.stack(token_masks, dim=-1)
            if sep_reward:
                advantages = advantages_per_func.sum(dim=2)
            else:
                rewards = rewards_per_func.sum(dim=1) # (B*G, L)
                # Compute grouped-wise rewards
                mean_grouped_rewards = rewards.view(-1, self.num_generations, completion_ids.size(1)).mean(dim=1) #(B, L)
                std_grouped_rewards = rewards.view(-1, self.num_generations, completion_ids.size(1)).std(dim=1) # (B, L)

                # Normalize the rewards to compute the advantages
                mean_grouped_rewards = mean_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
                std_grouped_rewards = std_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
                advantages = (rewards - mean_grouped_rewards) / (std_grouped_rewards + 1e-4)
        else:
            rewards_per_func = torch.zeros(len(prompts), len(self.reward_funcs), device=device)
            for i, (reward_func, reward_processing_class) in enumerate(
                zip(self.reward_funcs, self.reward_processing_classes)
            ):
                if isinstance(reward_func, PreTrainedModel):
                    raise
                    if is_conversational(inputs[0]):
                        messages = [{"messages": p + c} for p, c in zip(prompts, completions)]
                        texts = [apply_chat_template(x, reward_processing_class)["text"] for x in messages]
                    else:
                        texts = [p + c for p, c in zip(prompts, completions)]
                    reward_inputs = reward_processing_class(
                        texts, return_tensors="pt", padding=True, padding_side="right", add_special_tokens=False
                    )
                    with torch.inference_mode():
                        rewards_per_func[:, i] = reward_func(**reward_inputs).logits[:, 0]  # Shape (B*G,)
                else:
                    # Repeat all input columns (but "prompt" and "completion") to match the number of generations
                    reward_kwargs = {key: [] for key in inputs[0].keys() if key not in ["prompt", "completion"]}
                    for key in reward_kwargs:
                        for example in inputs:
                            # Repeat each value in the column for `num_generations` times
                            reward_kwargs[key].extend([example[key]] * self.num_generations)
                    output_reward_func = reward_func(prompts=prompts, completions=completions, **reward_kwargs)
                    rewards_per_func[:, i] = torch.tensor(output_reward_func, dtype=torch.float32, device=device)

            # Sum the rewards from all reward functions
            rewards = rewards_per_func.sum(dim=1)

            # Compute grouped-wise rewards
            mean_grouped_rewards = rewards.view(-1, self.num_generations).mean(dim=1) #(B, G)
            std_grouped_rewards = rewards.view(-1, self.num_generations).std(dim=1)

            # Normalize the rewards to compute the advantages
            mean_grouped_rewards = mean_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
            std_grouped_rewards = std_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
            advantages = (rewards - mean_grouped_rewards) / (std_grouped_rewards + 1e-4)

            advantages = advantages.unsqueeze(1)
            reward_per_func = {}
            for i, reward_func in enumerate(self.reward_funcs):
                if isinstance(reward_func, PreTrainedModel):
                    reward_func_name = reward_func.config._name_or_path.split("/")[-1]
                else:
                    reward_func_name = reward_func.__name__
                import ipdb; ipdb.set_trace()
                raise
                reward_per_func[reward_func_name] = rewards_per_func[:, i].mean().item() / (1e-8 + token_masks[..., i].sum())

        # x - x.detach() allows for preserving gradients from x
        per_token_loss = torch.exp(per_token_logps - per_token_logps.detach()) * advantages
        per_token_loss = -(per_token_loss - self.beta * per_token_kl)
        loss = ((per_token_loss * completion_mask).sum(dim=1) / completion_mask.sum(dim=1)).mean()

        # Log the metrics
        completion_length = completion_mask.sum(1).float().mean().item()



        reward = rewards_per_func.sum(1).mean().item()
        reward_std = std_grouped_rewards.mean().item()

        mean_kl = ((per_token_kl * completion_mask).sum(dim=1) / completion_mask.sum(dim=1)).mean()
        kl = mean_kl.item()

        return loss, {
            "reward": reward,
            "reward_std": reward_std,
            "kl": kl,
            "completion_length": completion_length,
            **reward_per_func,
        }
    
    def training_step(self, batch, batch_idx):
        loss, metrics = self.forward(**batch)
        self.log("train/loss", loss, add_dataloader_idx=False)
        for key, value in metrics.items():
            self.log(f"train/{key}", value, prog_bar=key=="reward", add_dataloader_idx=False)
        return loss
    
    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        loss, metrics = self.forward(**batch)
        self.log(f"val/{dataloader_idx}/loss", loss, add_dataloader_idx=False)
        for key, value in metrics.items():
            self.log(f"val/{dataloader_idx}/{key}", value, prog_bar=key=="reward", add_dataloader_idx=False)
        return loss

    def predict_step(self, batch, batch_idx):
        prompt_inputs = batch['prompt_inputs']
        generation_config = GenerationConfig(
            max_new_tokens=2048,
            do_sample=False,
            # temperature=0.9,
            pad_token_id=self.tokenizer.pad_token_id,

            # temperature=0.6,
            # topk=-1,
            # min_p=0.0,
            # repetition_penalty=1.0,
        )
        prompt_completion_ids = self.model.generate(
            **prompt_inputs, generation_config=generation_config
        )
        prompt_length = prompt_inputs["input_ids"].size(1)
        completion_ids = prompt_completion_ids[:, prompt_length:]
        completions = self.tokenizer.batch_decode(completion_ids, skip_special_tokens=True)
        predictions = {}
        for ind, question, answer, completion in zip(batch['ind'], batch['question'], batch['answer'], completions):
            print(completion)
            predictions[f"Question {ind}"] = {
                "question": question,
                "answer": answer,
                "prediction": completion
            }
        return predictions
    
    def on_save_checkpoint(self, checkpoint):
        new_state_dict = {}
        for name, param in checkpoint['state_dict'].items():
            if name.startswith('model.'):
                continue
            new_state_dict[name] = param
        checkpoint['state_dict'] = new_state_dict

        peft_params = get_peft_model_state_dict(self.model)
        checkpoint['peft_model'] = peft_params

        super().on_save_checkpoint(checkpoint)

    def on_load_checkpoint(self, checkpoint):
        super().on_load_checkpoint(checkpoint)
        set_peft_model_state_dict(self.model, checkpoint.pop('peft_model'))
