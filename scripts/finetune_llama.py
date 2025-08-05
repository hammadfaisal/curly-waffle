import unsloth
from unsloth import FastLanguageModel, is_bfloat16_supported

import sys, os
from datasets import load_dataset, Dataset, load_from_disk
import torch

from peft import (LoraConfig, TaskType, get_peft_model,
                  prepare_model_for_kbit_training, PeftModel, PeftConfig)
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, DataCollatorForLanguageModeling)
from tqdm import tqdm
import pdb
import random
import json
from trl import DataCollatorForCompletionOnlyLM, SFTTrainer
from utils_llama import read_cli, get_config, override_config

import transformers
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if "cuda" in device.type:
    from unsloth import FastLanguageModel, is_bfloat16_supported
else:
    is_bfloat16_supported = False
use_bf16 = torch.cuda.is_bf16_supported()
#pdb.set_trace()
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# Model and tokenizer paths
cargs = read_cli()
args = get_config(cargs['config'])
args = override_config(args, cargs)
LANG = args["lang"]


#Unsloth
max_seq_length = args["model"]["max_seq_length"]
dtype=None
load_in_4bit = True
MODEL_PATH = "unsloth/Meta-Llama-3.1-8B-Instruct-unsloth-bnb-4bit"
use_bf16 = torch.cuda.is_bf16_supported()
#Unsloth
if args["load_cpt"]:
    #use_bf16 = False
    #tokenizer = AutoTokenizer.from_pretrained(args["model"]["cpt_path"])
    #Final
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = args["model"]["cpt_path"],
        max_seq_length = max_seq_length,
        dtype = torch.bfloat16 if use_bf16 else torch.float16,
        load_in_4bit = load_in_4bit,
        #local_files_only=True,
        # token = "hf_...", # use one if using gated models like meta-llama/Llama-2-7b-hf
    )
    print("Loaded modl and tokenizer")
    

else:
    pdb.set_trace()
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = MODEL_PATH,
        max_seq_length = max_seq_length,
        dtype = dtype,
        load_in_4bit = load_in_4bit,
        # token = "hf_...", # use one if using gated models like meta-llama/Llama-2-7b-hf
    )

model = FastLanguageModel.get_peft_model(
    model,
    r = 16, # Choose any number > 0 ! Suggested 8, 16, 32, 64, 128
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj",],
    lora_alpha = 64,
    lora_dropout = 0, # Supports any, but = 0 is optimized
    bias = "none",    # Supports any, but = "none" is optimized
    # [NEW] "unsloth" uses 30% less VRAM, fits 2x larger batch sizes!
    use_gradient_checkpointing = "unsloth", # True or "unsloth" for very long context
    random_state = 3407,
    use_rslora = False,  # We support rank stabilized LoRA
    loftq_config = None, # And LoftQ
    #dtype = torch.bfloat16 if use_bf16 else torch.float16,  # Ensure consistent dtype
)

for name, param in model.named_parameters():
    if "embed_tokens" in name:
        param.requires_grad = True  # Make embeddings trainable
    else:
        #param.requires_grad = False
        if param.ndim == 1:
            param.data = param.data.to(torch.bfloat16 if use_bf16 else torch.float16)


tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"
def print_trainable_parameters(model):
    """
    Prints the number of trainable parameters in the model.
    """
    trainable_params = 0
    all_param = 0
    for par_name, param in model.named_parameters():
        all_param += param.numel()
        if param.requires_grad:
            print("Trainable: ",par_name)
            trainable_params += param.numel()
    print(f"trainable params: {trainable_params} || all params: {all_param} || trainable%: {100 * trainable_params / all_param}")


print_trainable_parameters(model)
REL_FILE = "nyt10m_manual/nyt10m_rel2id.json"
ONT_FILE = "nyt10m_manual/nyt10mont.txt"

all_rels = []
with open(REL_FILE, "r") as f:
    data = json.load(f)
    all_rels = list(data.keys())
# remove NA 
all_rels.remove("NA")

def collate_fn(batch, pad_token_id=0):
    max_input_len = max([len(x['input_ids']) for x in batch])

    input_ids = np.ones((len(batch), max_input_len), dtype=np.int64) * pad_token_id
    labels = np.ones((len(batch), max_input_len), dtype=np.int64) * -100
    attn_mask = np.zeros((len(batch), max_input_len), dtype=np.int64)

    for ii, entry in enumerate(batch):
        input_ids[ii, :len(entry['input_ids'])] = entry['input_ids'].cpu().numpy()
        labels[ii, :len(entry['labels'])] = entry['labels'].cpu().numpy()
        attn_mask[ii, :len(entry['input_ids'])] = 1

    ret = {
        'input_ids': torch.tensor(input_ids),
        'labels': torch.tensor(labels),
        'attention_mask': torch.tensor(attn_mask)
    }
    return ret

from torch.nn.utils.rnn import pad_sequence

def collate_fn2(batch, pad_token_id=0):
    # Get max length once
    max_input_len = max(len(x['input_ids']) for x in batch)
    batch_size = len(batch)
    
    # Create tensors on CPU first (for proper pinning)
    input_ids = torch.full((batch_size, max_input_len), pad_token_id, dtype=torch.long)
    labels = torch.full((batch_size, max_input_len), -100, dtype=torch.long)
    attn_mask = torch.zeros((batch_size, max_input_len), dtype=torch.long)
    
    # Fill tensors
    for ii, entry in enumerate(batch):
        seq_len = len(entry['input_ids'])
        input_ids[ii, :seq_len] = entry['input_ids']
        labels[ii, :seq_len] = entry['labels']
        attn_mask[ii, :seq_len] = 1
    
    return {
        'input_ids': input_ids,
        'labels': labels,
        'attention_mask': attn_mask
    }

def format_func(sample, tokenizer):
    inputs = sample['prompt']
    outputs = sample['completion']
    combined = inputs + outputs
    #pdb.set_trace()
    gen_prompt = tokenizer.apply_chat_template(inputs, tokenize=False, add_generation_prompt=True)
    comb_prompt = tokenizer.apply_chat_template(combined, tokenize=False, add_generation_prompt=False)

    gen_ids = tokenizer(gen_prompt, truncation=True, padding=True, max_length=max_seq_length)['input_ids']
    comb_ids = tokenizer(comb_prompt, truncation=True, padding=True, max_length=max_seq_length)['input_ids']

    for ii in range(len(gen_ids)):
        assert gen_ids[ii] == comb_ids[ii]

    sample['input_ids'] = comb_ids
    sample['attention_mask'] = [1] * len(comb_ids)
    sample['labels'] = [-100 if ii <= len(gen_ids) else comb_ids[ii] for ii in range(len(comb_ids))]

    sample['gen'] = gen_prompt
    #print(sample['labels'])
    return sample

def format_func2(example, tokenizer):
    prompt_str = tokenizer.apply_chat_template(example["prompt"], tokenize=False, add_generation_prompt=True)
    full_str = tokenizer.apply_chat_template(example["prompt"] + example["completion"], tokenize=False)
    
    prompt_ids = tokenizer(prompt_str, truncation=True, max_length=max_seq_length)["input_ids"]
    full_ids = tokenizer(full_str, truncation=True, max_length=max_seq_length)["input_ids"]
    
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
    example["input_ids"] = full_ids
    example["attention_mask"] = [1] * len(full_ids)
    example["labels"] = labels
    return example


def insert_markers(text, head_pos, tail_pos):
    # head_pos = example["h"]["pos"]
    # tail_pos = example["t"]["pos"]

    # Insert markers from right to left to maintain position accuracy
    #pdb.set_trace()
    rev = False
    if head_pos[0] > tail_pos[0]:
        rev = True
    if rev:
        text = (text[:head_pos[1]] + " </Head>" + text[head_pos[1]:])
        text = (text[:head_pos[0]] + "<Head> " + text[head_pos[0]:])
        text = (text[:tail_pos[1]] + " </Tail>" + text[tail_pos[1]:])
        text = (text[:tail_pos[0]] + "<Tail> " + text[tail_pos[0]:])
    else:
        text = (text[:tail_pos[1]] + " </Tail>" + text[tail_pos[1]:])
        text = (text[:tail_pos[0]] + "<Tail> " + text[tail_pos[0]:])
        text = (text[:head_pos[1]] + " </Head>" + text[head_pos[1]:])
        text = (text[:head_pos[0]] + "<Head> " + text[head_pos[0]:])
    return text

def sample_strat(data):
    cnt_dict = {}
    it_dict = {}
    #pdb.set_trace()
    ret_list = data
    # for it in data:
    #     h, t = it['h']['id'], it['t']['id']
    #     key = h + "###" + t
    #     if key not in cnt_dict:
    #         cnt_dict[key] = 0
    #         it_dict[key] = []
    #     cnt_dict[key] += 1
    #     it_dict[key].append(it)
    # ret_list = []
    cnt_rels = {}
    total_rels = 0
    for it in data:
        rels_ = it['relation']
        #ret_list += it_dict[key]
        for rel_ in rels_:
            if rel_ not in cnt_rels:
                cnt_rels[rel_] = 0
            cnt_rels[rel_] += 1
            total_rels += 1
    cnt_NA = int(0.1 * total_rels)
    new_list = []
    cnt_ = 0
    for it in ret_list:
        if it['relation'][0] == "NA":
            cnt_ += 1
            if cnt_ >= cnt_NA:
                continue
        new_list.append(it)
    #pdb.set_trace()
    return new_list
    
def get_pare_format(data):
    ret_data = []
    for key in data:
        write_st = ""
        head, tail = data[key][0]["head"], data[key][0]["tail"]
        rels = set()
        for item in data[key]:
            sent = insert_markers(item["text"], item["hpos"], item["tpos"])
            write_st += sent + " "
            #if item['relation'] not in rels:
            rels.add(item['relation'])
        ret_data.append({"text": write_st.rstrip(), "head": head, "tail": tail, "relation": sorted(list(set(rels)))})
    ret_data = sample_strat(ret_data)
    return ret_data

def load_data_from_txt(file_path1):
    train_data = {}
    na_count = 0
    total_count = 0
    
    # First pass: load all data and count NAs
    with open(file_path1, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                item = eval(line.strip())
                key = str(item['h']['id'])+"##"+str(item['t']['id'])
                if key not in train_data:
                    train_data[key] = []
                
                hpos, tpos = item["h"]["pos"], item["t"]["pos"]
                head_ = item['text'][hpos[0]:hpos[1]]
                tail_ = item['text'][tpos[0]:tpos[1]]
                
                # Count NA relations
                if "NA" in item["relation"]:
                    na_count += 1
                total_count += 1
                
                train_data[key].append({
                    'text': item['text'],
                    "hpos": item["h"]["pos"],
                    "tpos": item["t"]["pos"],
                    "head": head_,
                    "tail": tail_,
                    'relation': item["relation"]
                })
                
            except (json.JSONDecodeError, SyntaxError) as e:
                print(f"Error parsing line: {line}")
                continue
    
    # Calculate maximum allowed NA bag instances (10% of total)
    max_na = int(0.1 * total_count)
    na_to_remove = max(0, na_count - max_na)
    
    # Second pass: filter out excess NAs if needed
    if na_to_remove > 0:
        print(f"Removing {na_to_remove} excess NA instances (had {na_count}, max allowed {max_na})")
        
        # Collect all NA instances
        na_instances = []
        other_instances = []
        
        for key in train_data:
            for item in train_data[key]:
                if "NA" in item["relation"]:
                    na_instances.append((key, item))
                else:
                    other_instances.append((key, item))
        
        # Randomly sample NA instances to keep
        random.shuffle(na_instances)
        kept_na = na_instances[na_to_remove:]
        
        # Rebuild train_data
        train_data = {}
        for key, item in other_instances + kept_na:
            if key not in train_data:
                train_data[key] = []
            train_data[key].append(item)
    
    # Convert to final format and shuffle
    train_data = get_pare_format(train_data)
    random.shuffle(train_data)
    
    # Verify final counts
    final_na = sum(1 for item in train_data if "NA" in item["relation"])
    print(f"Final counts - Total: {len(train_data)}, NA: {final_na} ({final_na/len(train_data):.1%})")
    
    return train_data
    

    return train_data

def load_data_raft(file_path1):
    train_data = []
    with open(file_path1, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                # Parse each line as JSON
                item = eval(line.strip())
                #pdb.set_trace()
                train_data.append(item)
            except json.JSONDecodeError as e:
                print(f"Error parsing line: {line}")
                continue
    random.shuffle(train_data)
    #train_data = filter_single(train_data)
    

    return train_data

def create_prompt(example):
    text = example["text"]
    head_entity = example["h"]["name"]
    tail_entity = example["t"]["name"]

    # Add entity markers to text
    head_pos = example["h"]["pos"]
    tail_pos = example["t"]["pos"]

    # Insert markers from right to left to maintain position accuracy
    #pdb.set_trace()
    rev = False
    if head_pos[0] > tail_pos[0]:
        rev = True
    if rev:
        text = (text[:head_pos[1]] + "</Head>" + text[head_pos[1]:])
        text = (text[:head_pos[0]] + "<Head>" + text[head_pos[0]:])
        text = (text[:tail_pos[1]] + "</Tail>" + text[tail_pos[1]:])
        text = (text[:tail_pos[0]] + "<Tail>" + text[tail_pos[0]:])
    else:
        text = (text[:tail_pos[1]] + "</Tail>" + text[tail_pos[1]:])
        text = (text[:tail_pos[0]] + "<Tail>" + text[tail_pos[0]:])
        text = (text[:head_pos[1]] + "</Head>" + text[head_pos[1]:])
        text = (text[:head_pos[0]] + "<Head>" + text[head_pos[0]:])
    system_prompt = "Choose all applicable relations between head and tail entities in the following passages from the given set of relations.\n"+', '.join(all_rels)+".\nPrint each relation in a new line. If none of the relations are applicable, output 'NA'."
    #ONT_FILE = "nyt10mont.txt"
    with open(ONT_FILE, "r") as f:
        ont_exp = f.read()
    system_prompt = system_prompt + "\n" + ont_exp
    
    # messages = [{"role": "system", "content": "Choose all applicable relations between head and tail entities in the following passages from the given set of relations.\n"+', '.join(all_rels)+".\nDo not choose the relations not implied by the passage even if they exist in real world.\nIf none of the relations are applicable, output 'NA'."}]
    messages = [{"role": "system", "content": system_prompt}]
    # if icl:
    #     for eg in examples:
    #         # new_eg1 = subquery(eg[0], eg[1], eg[2], eg[3])
    #         # if (new_eg1 != eg[1]) :
    #         #     print(eg[0], eg[1], new_eg1,sep="\n")
    #         instr = f"Head: {eg[2]}, Tail: {eg[3]}"
    #         messages.append({"role": "user", "content": eg[0]+"\n"+instr})
    #         messages.append({"role": "assistant", "content": '\n'.join(eg[1])})
    
    instr = f"Head: {head_entity}, Tail: {tail_entity}"
    #pdb.set_trace()
    messages.append({"role": "user", "content": text+"\n"+instr})
    response_ = [{"role": "assistant", "content": example['relation']}]
    #print("Input", messages)
    #print("Output", response_)
    return {
        "prompt": messages,  # Use the first batch element
        "completion": response_
    }

def create_prompt_raft(example):
    system_prompt = "Choose all applicable relations between head and tail entities in the following passages from the given set of relations.\n"+', '.join(all_rels)+".\nPrint each relation in a new line. If none of the relations are applicable, output 'NA'."
    with open(ONT_FILE, "r") as f:
        ont_exp = f.read()
    system_prompt = system_prompt + "\n" + ont_exp

    # messages = [{"role": "system", "content": "Choose all applicable relations between head and tail entities in the following passages from the given set of relations.\n"+', '.join(all_rels)+".\nDo not choose the relations not implied by the passage even if they exist in real world.\nIf none of the relations are applicable, output 'NA'."}]
    messages = [{"role": "system", "content": system_prompt}]
    
    examples = example['examples']
    #pdb.set_trace()
    for eg, head_,tail_,rel_ in zip(examples['texts'],examples['heads'],examples['tails'],examples['rels']) :
        # new_eg1 = subquery(eg[0], eg[1], eg[2], eg[3])
        # if (new_eg1 != eg[1]) :
        #     print(eg[0], eg[1], new_eg1,sep="\n")
        instr = f"Head: {head_}, Tail: {tail_}"
        messages.append({"role": "user", "content": eg+"\n"+instr})
        messages.append({"role": "assistant", "content": rel_})

    query = example['query']['text']
    head, tail =  example['query']['h'], example['query']['t']
    relation = example['query']['rel']
    instr = f"Head: {head}, Tail: {tail}"
    #pdb.set_trace()
    messages.append({"role": "user", "content": query+"\n"+instr})
    response_ = [{"role": "assistant", "content": relation}]
    #print("Input", messages)
    #print("Output", response_)
    return {
        "prompt": messages,  # Use the first batch element
        "completion": response_
    }

import os, sys, pdb
import torch

import numpy as np
from copy import deepcopy
from functools import partial
from collections import Counter
from datasets import Dataset
from transformers import IntervalStrategy, GenerationConfig, Trainer, TrainingArguments

# cargs = read_cli()
# args = get_config(cargs['config'])
# args = override_config(args, cargs)
#pdb.set_trace()
local_rank = os.environ.get('LOCAL_RANK', '')
report_to = 'tensorboard'

seed = args['train']['seed']
np.random.seed(seed)
torch.manual_seed(seed)

print("Loaded model and tokenizer successfully")
#train_dataset = load_bn_dataset(args['datapath'], 'train', history_size=args['model'].get('history_size', None), mode=args['model'].get('mode', "hints_only"))
val_mode = args['model'].get('mode', "hints_only")
if val_mode == 'mixture':
    val_mode = 'hints_only'
#val_dataset = load_bn_dataset(args['datapath'], 'valid', history_size=args['model'].get('history_size', None), mode=val_mode)
# Load data
if not args["load_cpt"]:
    train_data = load_data_from_txt('nyt10m/Translate-train/{}_train.txt'.format(LANG))
    valid_data = load_data_from_txt('nyt10m/Translate-train/{}_val.txt'.format(LANG))
    # Convert to datasets
    train_dataset = Dataset.from_list(train_data)
    valid_dataset = Dataset.from_list(valid_data)
    #pdb.set_trace()
    # Convert the dataset to the required format
    train_dataset = train_dataset.map(create_prompt)
    valid_dataset = valid_dataset.map(create_prompt)

else:
    train_data = load_data_raft("raft_data/train_{}_distinct_mskFalse_MAX_single_sent_bag.jsonl".format(LANG))
    valid_data = train_data

    train_dataset = Dataset.from_list(train_data)
    valid_dataset = Dataset.from_list(valid_data)
    #pdb.set_trace()
    # Convert the dataset to the required format
    train_dataset = train_dataset.map(create_prompt_raft)
    valid_dataset = valid_dataset.map(create_prompt_raft)

func = partial(format_func2, tokenizer=tokenizer)
train_dataset = train_dataset.map(func, batched=False)
val_dataset = valid_dataset.map(func, batched=False)
train_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"], device="cuda:0")
train_dataset = train_dataset.filter(lambda x: len(x['input_ids']) <= max_seq_length)
val_dataset = val_dataset.filter(lambda x: len(x['input_ids']) <= max_seq_length)
# print('-' * 120)
# print()
# print(tokenizer.decode(train_dataset[5]['input_ids']))
# print()
for i in range(10):
    print(train_dataset[i]['input_ids'])
    print(train_dataset[i]['labels'])
OUT_DIR=args['destpath']+"_"+MODEL_PATH.split("/")[-1].strip()
if args["load_cpt"]:
    OUT_DIR = OUT_DIR + "_cpt_raft"

train_args = TrainingArguments(
    output_dir=OUT_DIR,
    overwrite_output_dir=True,
    remove_unused_columns=True,
    log_level='debug',
    #per_device_train_batch_size=args['train']['per_device_train_batch_size'],
    per_device_train_batch_size=8,
    #per_device_eval_batch_size=16,
    per_device_eval_batch_size=1,
    num_train_epochs=args['train']['num_epochs'],
    learning_rate=args['train']['learning_rate'],
    max_steps=args['train']['max_steps'],
    save_strategy="steps",
    save_steps=250,
    seed=args['train']['seed'],
    gradient_checkpointing=args['train'].get('gradient_checkpointing', False),
    #evaluation_strategy="no",
    eval_steps=None,
    #gradient_accumulation_steps=args['train']['gradient_accumulation_steps'],
    gradient_accumulation_steps=4,
    logging_steps=5,
    ddp_find_unused_parameters=False,
    save_total_limit=args['train'].get('save_total_limit', 5),
    load_best_model_at_end=False,
    metric_for_best_model=args['train'].get('metric_for_best_model'),
    greater_is_better=args['train'].get('greater_is_better'),
    report_to=report_to,
    run_name=args['experiment_name'],
    warmup_ratio=args['train'].get('warmup_ratio', 0.0),
    dataloader_drop_last=True,
    lr_scheduler_type=args['train'].get('lr_scheduler', 'constant'),
    group_by_length=args['train'].get('group_by_length', False),
    #torch_compile=args['train'].get('torch_compile', False),
    # Unsloth
    optim = "adamw_8bit",
    #fp16 = not is_bfloat16_supported(),
    #bf16 = is_bfloat16_supported(),
    fp16 = not use_bf16,
    bf16 = use_bf16,
    torch_compile=False,
    #fp16_full_eval=True,
    weight_decay=0.01,
)

#func = partial(collate_fn, pad_token_id=tokenizer.pad_token_id)
response_template_ids = tokenizer.encode("<|start_header_id|>assistant<|end_header_id|>\u000a\u000a", add_special_tokens=False)

model = model.to(dtype=torch.bfloat16 if use_bf16 else torch.float16)
model.to("cuda")
func = partial(collate_fn2, pad_token_id=tokenizer.pad_token_id)

print("Model parameter dtypes:")
for name, param in model.named_parameters():
    print(f"{name}: {param.dtype}")

# Check sample batch dtypes
sample_batch = collate_fn2([train_dataset[0]])
print("\nSample batch dtypes:")
for k, v in sample_batch.items():
    print(f"{k}: {v.dtype}")
trainer = Trainer(
    model=model, args=train_args,
    train_dataset=train_dataset, eval_dataset=val_dataset,
    tokenizer=tokenizer, data_collator=func
)

try:
    os.makedirs(OUT_DIR)
    os.makedirs(os.path.join(OUT_DIR, "full_model"))
except:
    pass
    
trainer.train()

trainer.save_model(OUT_DIR)
tokenizer.save_pretrained(OUT_DIR)
model.save_pretrained(os.path.join(OUT_DIR, "full_model"))
