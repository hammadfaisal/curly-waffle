import torch
#from unsloth import FastLanguageModel
from transformers import AutoTokenizer
from peft import PeftModel
import json
from dotenv import load_dotenv, find_dotenv
import openai
from together import Together



import json
import numpy as np
import subprocess
# from dotenv import load_dotenv, find_dotenv
import os, pdb, sys
# import openai
from tqdm import tqdm
import random

import sys
from transformers import (AutoModelForCausalLM, AutoTokenizer)
LANG=sys.argv[1]
ENV_FILE = ".env"
ONT_FILE = "nyt10mont.txt"

SOURCE_PATH = "benchmark/nyt10m/{}_final.jsonl".format(LANG)

ONT=True
ICL=False

FULL_TRAIN_PATH = "nyt10m/Translate-train/{}_train.txt".format(LANG)
REL_FILE = "nyt10m/nyt10m_rel2id.json"
model_name = sys.argv[2]
base_name = model_name.split("/")[0].strip()
#model_name = "unsloth/Meta-Llama-3.1-8B-Instruct-unsloth-bnb-4bit"

OUTPUT_DIR = "gpt4_out"


run_id = base_name +LANG+"_"+model_name.split("/")[-1]
print(run_id)

total_tokens = 0
random.seed(0)
np.random.seed(0)


if "gpt" in model_name:
    from dotenv import load_dotenv, find_dotenv
    import openai
    import tiktoken
    encoding = tiktoken.get_encoding("o200k_base")
    load_dotenv(os.path.join(os.path.dirname(ENV_FILE), '.env'), override=True)

    openaiClient = openai.OpenAI(api_key=os.environ.get('OPENAI_API_KEY'))

def num_tokens_from_messages(messages, model = "gpt-4-0613"):
    """Return the number of tokens used by a list of messages."""
    if model in {
        "gpt-3.5-turbo-0613",
        "gpt-3.5-turbo-16k-0613",
        "gpt-4-0314",
        "gpt-4-32k-0314",
        "gpt-4-0613",
        "gpt-4-32k-0613",
        }:
        tokens_per_message = 3
        tokens_per_name = 1
    elif model == "gpt-3.5-turbo-0301":
        tokens_per_message = 4  # every message follows <|start|>{role/name}\n{content}<|end|>\n
        tokens_per_name = -1  # if there's a name, the role is omitted
    elif "gpt-3.5-turbo" in model:
        print("Warning: gpt-3.5-turbo may update over time. Returning num tokens assuming gpt-3.5-turbo-0613.")
        return num_tokens_from_messages(messages, model="gpt-3.5-turbo-0613")
    elif "gpt-4" in model:
        print("Warning: gpt-4 may update over time. Returning num tokens assuming gpt-4-0613.")
        return num_tokens_from_messages(messages, model="gpt-4-0613")
    else:
        raise NotImplementedError(
            f"""num_tokens_from_messages() is not implemented for model {model}."""
        )
    num_tokens = 0
    for message in messages:
        num_tokens += tokens_per_message
        for key, value in message.items():
            num_tokens += len(encoding.encode(value))
            if key == "name":
                num_tokens += tokens_per_name
    num_tokens += 3  # every reply is primed with <|start|>assistant<|message|>
    return num_tokens

load_dotenv('.env', override=True)

if "gpt" in model_name:
    client = openai.OpenAI(api_key=os.environ.get('OPENAI_API_KEY'))
else:
    client = Together(api_key=os.environ.get('TOGETHER_API_KEY'))

def reqGpt(messages, model_name="gpt") :
    if "gpt" in model_name:
        response = client.chat.completions.create(
            model="gpt-4o-2024-05-13",
            messages=messages,
            temperature=0.0,
            max_tokens=512,
            top_p=1,
            timeout=60,
        )
        return response
    else:
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=0.0,
                max_tokens=256,
                top_p=1,
                timeout=15
            )
            if (response.choices[0].finish_reason == 'content_filter') :
                raise("Content filter")
            return response
        except Exception as e:
            print("Error in reqGpt:", e)
            raise

def subquery(sent, rel_list, head, tail) :
    messages = [{"role": "system", "content": "Choose all applicable relations between head and tail entities in the following passage from the given set of relations.\n"+', '.join(rel_list)+".\nDo not choose the relations not implied by the passage even if they exist in real world.\nIf none of the relations are applicable, output 'NA'."}]
    messages.append({"role": "user", "content": sent})
    messages.append({"role": "assistant", "content": "Head: "+head+", Tail: "+tail})
    response = reqGpt(messages)
    response = response.choices[0].message.content.strip()
    rels = response.split("\n")
    frels = []
    for x in rels:
        # assert(',' not in x)
        x1 = x.split(",")
        for y in x1:
            frels.append(y.strip())

    return frels

def queryGpt(query, top5rel, err_file, out_file, head, tail, model_name, icl=False, ONT=True) :
    top5rel = top5rel[::-1]
    system_prompt = "Choose all applicable relations between head and tail entities in the following passages from the given set of relations.\n"+', '.join(top5rel)+".\nPrint each relation in a new line. If none of the relations are applicable, output 'NA'."
    with open(ONT_FILE, "r") as f:
        ont_exp = f.read()
    ont_lines = ont_exp.split("\n")
    ont_exp = ""
    for rel in top5rel:
        for line in ont_lines:
            if line.startswith(rel):
                ont_exp += line + "\n"
                break
    

    system_prompt = system_prompt + "\n" + ont_exp
    
    messages = [{"role": "system", "content": system_prompt}]
    
    instr = f"Head: {head}, Tail: {tail}"
    messages.append({"role": "user", "content": query+"\n"+instr})
    response = reqGpt(messages, model_name)


    if (response.choices[0].finish_reason != 'stop') :
        with open(err_file, "a") as f:
            f.write(str(messages)+"\n")
            f.write("Response\n"+str(response)+"\n\n")
    

    response = response.choices[0].message.content.strip()
    
    with open(out_file, "a") as f:
        f.write(str(messages)+"\n")
        f.write(str(1000)+"\n")
        f.write("Response\n"+str(response)+"\n\n")


    return response

def text_norm(text) :
    text = text.strip()
    return text

def add_brackets(text, pos, lb = '[', rb = ']'):
    return text[:pos[0]] + lb + text[pos[0]:pos[1]] + rb + text[pos[1]:]

def add_double_brackets(text, pos1, pos2, lb1="<Head> ", rb1=" </Head>", lb2="<Tail> ", rb2=" </Tail>") :
    text = add_brackets(text, pos1, lb1, rb1)
    if (pos2[0] > pos1[1]) :
        pos2 = (pos2[0] + len(lb1)+len(rb1), pos2[1] + len(lb1)+len(rb1))
    text = add_brackets(text, pos2, lb2, rb2)
    return text

def replace_brackets(text, head, tail, lb = '[', rb = ']'):
    text = text.replace("{"+head+"}", lb+head+rb).replace("{"+tail+"}", lb+tail+rb)
    return text
def replace_brackets_markers(text, head, tail, lb = '[', rb = ']'):
    text = text.replace("{"+head+"}", lb+" " + head+ " " + rb).replace("{"+tail+"}", lb+ " "+tail+" "+rb)
    return text

TOKENIZER_PATH=""
#MODEL_PATH = "unsloth/Meta-Llama-3.1-8B-Instruct-unsloth-bnb-4bit"
MODEL_PATH = sys.argv[2]
ADAPTER_PATH = ""  # From OUT_DIR in training script
MAX_SEQ_LENGTH = 8192
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LOAD_CPT = True

run_id += "_" + MODEL_PATH.split("/")[-1].strip()
# Load the tokenizer and base model

print(MODEL_PATH)
model_name = sys.argv[2]





all_rels = []
with open(REL_FILE, "r") as f:
    data = json.load(f)
    all_rels = list(data.keys())
# remove NA 
all_rels.remove("NA")

sent_examples = {}
if ICL:
    with open(EXAMPLE_PATH, "r") as f:
        for line in f:
            data = json.loads(line)
            sent_examples[text_norm(data["query"])] = data["top_docs"]

all_train_data = {}

if not os.path.exists(FULL_TRAIN_PATH):
    FULL_TRAIN_PATH = "nyt10m/trans_nyt_format/{}_train.txt".format(LANG)

with open(FULL_TRAIN_PATH, "r") as f:
    for line in f:
        data = json.loads(line)
        all_train_data[text_norm(data["text"])] = (data["h"]["pos"], data["t"]["pos"])
print(run_id)

PARE_TOP_FILE = "preds_top5/pred_{}_top5.txt".format(LANG)
run_id += PARE_TOP_FILE.split("/")[-1].split(".")[0] + "headtailnew_ont_top5relonly"
ONT_FILE = "nyt10mont.txt"



err_file = os.path.join(OUTPUT_DIR, "err_"+run_id+".txt")
out_file = os.path.join(OUTPUT_DIR, "out_"+run_id+".txt")
with open(err_file, "w") as f:
    f.write("")
with open(out_file, "w") as f:
    f.write("")

with open(SOURCE_PATH, "r") as f:
    all_lines = f.readlines()

idpredrep = [[] for i in range(len(all_lines))]
with open(PARE_TOP_FILE, "r") as f:
    for line in f:
        d = json.loads(line)
        idpredrep[int(d["entpair"][0])//2].append((d["relation"], d["score"]))

for i in range(len(all_lines)):
    idpredrep[i] = [x[0] for x in sorted(idpredrep[i], key=lambda x: x[1], reverse=True)]

for idx,line in enumerate(tqdm(all_lines)):
    data = json.loads(line)
    # should remove only from end
    #pdb.set_trace()
    try :
        #pdb.set_trace()
        query = replace_brackets_markers(data['text'], data["head"], data["tail"])
        #query = add_double_brackets(data["text"], data["hpos"], data["tpos"])
    except :
        #pdb.set_trace()
        query = add_double_brackets(data["text"], data["h"]["pos"], data["t"]["pos"])
    
    try :
        head = data["head"]
        tail = data["tail"]
    except :

        head = data["text"][data["h"]["pos"][0]:data["h"]["pos"][1]]
        tail = data["text"][data["t"]["pos"][0]:data["t"]["pos"][1]]
        
    response = queryGpt(query, idpredrep[idx], err_file, out_file, head, tail, model_name=model_name, icl=False, ONT=True)
       
