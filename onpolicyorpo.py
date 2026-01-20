from tqdm import tqdm
import torch
from torch.utils.data import DataLoader
from trl import ORPOTrainer, ORPOConfig
from datasets import Dataset as d2
from torch.utils.data import Dataset

def reranking_length(completions):
    def last_boxed_only_string(string):
        idx = string.rfind("\\boxed")
        if "\\boxed " in string:
            return "\\boxed " + string.split("\\boxed ")[-1].split("$")[0]
        if idx < 0:
            idx = string.rfind("\\fbox")
            if idx < 0:
                return None

        i = idx
        right_brace_idx = None
        num_left_braces_open = 0
        while i < len(string):
            if string[i] == "{":
                num_left_braces_open += 1
            if string[i] == "}":
                num_left_braces_open -= 1
                if num_left_braces_open == 0:
                    right_brace_idx = i
                    break
            i += 1

        if right_brace_idx is None:
            retval = None
        else:
            retval = string[idx:right_brace_idx + 1]

        return retval

    def remove_boxed(s):
        if s is None:
            return None
        if "\\boxed " in s:
            left = "\\boxed "
            assert s[:len(left)] == left
            return s[len(left):]

        left = "\\boxed{"

        assert s[:len(left)] == left
        assert s[-1] == "}"

        return s[len(left):-1]

    def extract_solution(solution_str: str) -> str:
        """Extract the final boxed solution from a solution string.

        Args:
            solution_str: Raw solution string that may contain multiple boxed answers

        Returns:
            The final boxed answer with box notation removed
        """
        return remove_boxed(last_boxed_only_string(solution_str))

    return extract_solution(completions)


def get_tokenize_fn(trainer):
    def fn(example):
        return trainer.tokenize_row(example)
    return fn
def train_on_policy_orpo(
    model,
    tokenizer,
    train_dataset,
    batch_size=4,
    max_new_tokens=1024,
    temperature=0.6,
    num_epochs=1
):
    from accelerate import Accelerator
    accelerator = Accelerator()

   
    config = ORPOConfig(
        beta=0.1,
        max_length=1280,
        per_device_train_batch_size= 4,
        padding_value=tokenizer.pad_token_id,
        output_dir="./output", 
        num_train_epochs=1,
        remove_unused_columns=False,
        save_strategy="no",
    )

    dummy_data = d2.from_dict({
        "prompt": ["placeholder prompt"],
        "chosen": ["placeholder chosen"],
        "rejected": ["placeholder rejected"],
    })

    trainer = ORPOTrainer(
        model=model,
        args=config,
        processing_class=tokenizer,
        train_dataset=dummy_data,
    )
   
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-6, weight_decay=0.0)
    dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    

    model, optimizer, dataloader = accelerator.prepare(
    model, optimizer, dataloader
)
    for epoch in range(num_epochs):
        epoch_replacements = []
        for batch in tqdm(dataloader, desc=f"Epoch {epoch + 1}"):
            local_replacements = []
            prompts = batch["question"]
            references = batch["solution"]
            answers = batch["answer"]
            idx = batch["idx"]
            prompts1 =[]
            for tmp in prompts:
                prompts1.append(tokenizer.apply_chat_template([{"role": "user", "content": tmp }], tokenize=False, add_generation_prompt=False)) 
            inputs = tokenizer(prompts1, return_tensors="pt", padding=True, truncation=True).to(accelerator.device)
            with torch.no_grad():
                gen_ids = model.module.generate(
                    **inputs,
                    do_sample=True,
                    temperature=temperature,
                    max_new_tokens=max_new_tokens,
                    pad_token_id=tokenizer.pad_token_id,
                )
            generated = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)

            
            chosen, rejected = [], []
            local_replacements = []
            for i in range(len(prompts)):
                ref_solution = references[i]
                gen_solution = generated[i].replace(prompts1[i].replace("<｜begin▁of▁sentence｜>",""), "")
                gold_answer = answers[i]
                try:
                    gen_answer = reranking_length(gen_solution)
                except Exception:
                    gen_answer = ""
                is_ref_better = reward_fn(gen_solution, ref_solution, gen_answer, gold_answer, tokenizer)
                is_ref_better = False
                if is_ref_better:
                    chosen.append(ref_solution)
                    rejected.append(gen_solution)
                else:
                    chosen.append(gen_solution)
                    rejected.append(ref_solution)
                    local_replacements.append((idx[i], gen_solution))
            local_replacements = [(int(x[0]), x[1]) for x in local_replacements]
            all_replacements = accelerator.gather_for_metrics(local_replacements)
            
            tokenized_rows = []
            for i in range(len(prompts1)):
                row = {
                        "prompt": prompts1[i],
                        "chosen": chosen[i],
                        "rejected": rejected[i],
                    }
                tokenized = trainer.tokenize_row(row)   
                tokenized_rows.append(tokenized)

            
            train_dataset_new = d2.from_dict({
                    key: [row[key] for row in tokenized_rows]
                    for key in tokenized_rows[0].keys()
                })

            trainer.train_dataset = train_dataset_new
            # prepare 内部 dataloader
            train_loader = accelerator.prepare(trainer.get_train_dataloader())
            for step, train_batch in enumerate(train_loader):
                loss = trainer.compute_loss(model=model, inputs=train_batch)
                optimizer.zero_grad()
                accelerator.backward(loss)
                accelerator.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            
            torch.cuda.empty_cache()
            
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            epoch_replacements.extend(all_replacements)
            for replace_idx, new_sol in epoch_replacements:
               
                train_dataset.replace(replace_idx, new_sol)
        accelerator.wait_for_everyone()
        dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        dataloader = accelerator.prepare(dataloader)
def reward_fn(policy_out, ref_out, policy_ans, ref_ans, tokenizer):
    if policy_ans == ref_ans:
        p_l = len(tokenizer(policy_out)['input_ids'])
        r_l = len(tokenizer(ref_out)['input_ids'])
        if p_l <= r_l:
            
            return False
        else:
            print("right, but too long",flush="True")
            return True
    else:
        print("false",flush="True")
        return True
class OnPolicyDPOData(Dataset):
    def __init__(self):
        with open('/home/chenshen/now.json', 'r') as f:
            now = json.load(f)
        data = []
        for tmp in now:
            q = next(iter(tmp))
            length = 1025
            solution = ""
            for k in tmp[q]:
                if k["length"] < length:
                    solution = k["solution"]
                    length = k["length"]
            if solution =="":
                continue
            d = dict()
            d['question'] = q.replace("<｜begin▁of▁sentence｜><｜User｜>","")
            # d['question']=tokenizer.apply_chat_template([{"role": "user", "content": d['question'] }], tokenize=False, add_generation_prompt=True)
            d['length'] = length
            d['answer'] = reranking_length(solution)
            d['solution'] = solution
            data.append(d)
        self.data = data
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        entry = self.data[idx]
        return {
            "question": entry["question"],
            "solution": entry["solution"],
            "length": entry["length"],
            "answer": entry["answer"],
            "idx":idx
        }
    def replace(self, idx, solution):
        self.data[idx]["solution"] = solution
if __name__ == "__main__":
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import json
    from datasets import disable_progress_bar
    from transformers.utils import logging as transformers_logging

    transformers_logging.set_verbosity_error()
    disable_progress_bar()

    tokenizer = AutoTokenizer.from_pretrained('deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B', trust_remote_code=True)

    # now = []
    # with open('shared-nvme/2025emnlp/gsm8k_deepscaler_result.json', 'r') as f:
    #     b = json.load(f)
    #     for tmp in b:
    #         d = tmp
    #         d['question'] = d['question'] + "Let's think step by step and output the final answer within \\boxed{}. "
    #         now.append(tmp)

    # data = []
    # for tmp in now:
    #     q = tmp['question']
    #     messages = [{"role": "user", "content": q}]
    #     q = tokenizer.apply_chat_template(messages, tokenize=False).replace("<｜begin▁of▁sentence｜>", "")
    #     length = tmp["length"]
    #     solution = tmp["solution"]
    #     if length < 1024 and len(solution) > 0:
    #         d = dict()
    #         d['question'] = q
    #         d['length'] = length
    #         d['answer'] = reranking_length(solution)
    #         d['solution'] = solution
    #         data.append(d)

    train_dataset = OnPolicyDPOData()
    dataloader = DataLoader(train_dataset, batch_size=2, shuffle=True)
    i = 0
    for tmp in dataloader:
        i+=1

    model = AutoModelForCausalLM.from_pretrained('deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B',  torch_dtype=torch.bfloat16,trust_remote_code=True)


    train_on_policy_orpo(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset
    )
    from accelerate import Accelerator
    accelerator = Accelerator()

    if accelerator.is_main_process:
        model.save_pretrained("/home/chenshen/onpolicyorpo_beta0.1_epoch1")
        tokenizer.save_pretrained("/home/chenshen/onpolicyorpo_beta0.1_epoch1")
    accelerator.end_training()