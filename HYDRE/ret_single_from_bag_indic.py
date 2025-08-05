import sys
import json
#from pre_bertscore.utils import get_tokenizer
from tqdm import tqdm
from collections import defaultdict
import numpy as np
import os
import time
from torch import Tensor
import copy
from transformers import AutoTokenizer, AutoModel, AutoModelForTokenClassification
#from sentence_transformers import SentenceTransformer
#from pre_bertscore import score
from multiprocessing import Pool, cpu_count

from transformers import pipeline
import pdb
import random
import torch
#from FlagEmbedding import BGEM3FlagModel
from contextlib import contextmanager

@contextmanager
def suppress_stdout_stderr():
    """
    Temporarily suppress stdout and stderr (redirect to os.devnull).
    Works for Python and C extension output.
    """
    # Save original file descriptors
    old_stdout_fd = os.dup(1)
    old_stderr_fd = os.dup(2)

    # Open null file
    null_fd = os.open(os.devnull, os.O_RDWR)

    try:
        # Redirect stdout and stderr to null
        os.dup2(null_fd, 1)
        os.dup2(null_fd, 2)
        yield
    finally:
        # Restore original stdout and stderr
        os.dup2(old_stdout_fd, 1)
        os.dup2(old_stderr_fd, 2)
        os.close(old_stdout_fd)
        os.close(old_stderr_fd)
        os.close(null_fd)

# changeable parameters
MASK = False
MASK_TOKEN = "[UNK]" # only for bert-base-uncased
# MASK_TOKEN = "<unk>" # only for roberta-base
LANG = sys.argv[1]
LARGER_BAG_FILE = "bags_data_{}_transtrain/sent_give_5_bag_pare5_SemanticFalse_nonna_en_distinct_mskTrue_MAX_sent_nottune.json".format(LANG)


OUT_DIR = "bags_data_{}_transtrain".format(LANG)

PARE_PRETRAIN_PATH = 'ckpt_{}_mlm_mbert_tapt_nyt10m/'.format(LANG)
PARE_CKPT = "ckpt_{}_mlm_mbert_tapt_nyt10m/module.pth.tar".format(LANG) #PATH to translate-train PARE checkpoint
REL2ID_PATH = "nyt10m/nyt10m_rel2id.json"
BATCH_SIZE = 16
TOPK = 5
#LANG = "en" # dont change without proper understanding

def seed_everything(seed=1234):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True

seed_everything(seed=2025)

# pare files, return (n, 25) tensor
# first dim is number of bags in order of entity ids
def get_pare_scores(data_file) :
    import framework
    import encoder
    import model1
    import model2 

    # # write sentences to file in nyt format, keys: text, h, t, relation
    # with open("pare_data.jsonl", "w") as f:
    #     for sent in sent_batch:
    #         json.dumps(sent)
    # print(data_file)
    pretrain_path = PARE_PRETRAIN_PATH
    train_file=data_file
    val_file=data_file
    test_file=data_file
    rel2id_file=REL2ID_PATH
    ckpt = PARE_CKPT

    rel2id = json.load(open(rel2id_file))

    # Define the passage encoder
    passage_encoder = encoder.PassageEncoderMLM(
        output_dir=pretrain_path,
        batch_size = BATCH_SIZE,
        mask_entity=False,
        mode="infer",
        lang_adapter=False
    )

    # Define the model
    # For NYT, use separate fully connected layers for NA and non-NA (a shared layer for all the non-NA labels)
    model_ = model2.PassageAttention(passage_encoder, len(rel2id), rel2id)
    #pdb.set_trace()
    framework_ = framework.PassageRE(
        model=model_,
        train_path=train_file,
        val_path=val_file,
        test_path=test_file,
        ckpt=ckpt,
        batch_size=BATCH_SIZE,
        max_epoch=10,
        #max_steps=200, 
        lr=1e-5,
        weight_decay=1e-5,
        opt='adamw',
        warmup_step = 30000 // BATCH_SIZE,
        devices = [0])

    framework_.load_state_dict(torch.load(ckpt, map_location='cuda:0')['state_dict'])
    # thresholds = framework_.eval_model(framework_.val_loader, tune_threshold=True)
    thresholds = 0.5
    result = framework_.eval_model_hammad(framework_.test_loader, threshold=thresholds, return_full=True)
    
    print(len(result), len(result)//(len(rel2id)-1))
    scores = torch.zeros((len(result)//(len(rel2id)-1), len(rel2id)))
    for i, res in enumerate(result):
        idx = int(res["entpair"][0])//2
        res_idx = res["relation"]
        scores[idx][res_idx] = res["score"]
    return scores




def get_gpu_mem_usage():
    device = torch.device('cuda:0')
    free, total = torch.cuda.mem_get_info(device)
    mem_used_MB = (total - free) / 1024 ** 2
    return mem_used_MB


def max_min_normalize(arr: Tensor, dim) -> Tensor:
    assert len(arr.shape) == 2, "Input tensor must be 2-dimensional"

    return (arr - arr.min(dim=dim, keepdim=True).values) / (arr.max(dim=dim, keepdim=True).values - arr.min(dim=dim, keepdim=True).values)


# input - > {"texts":[], "relations":[], "hs":[], "ts":[]}
def best_for_each_rel(all_bag_data, rel2id):
    data_file = "pare_data_choose_best_sent_from_bag_for_sent_{}.txt".format(LANG)
    idx = 0
    with open(data_file, "w") as f:
        for comb_data in all_bag_data :
            all_example_bags = comb_data["top_docs"]
            for bag_data in all_example_bags :
                for doc_tup in zip(bag_data["texts"], bag_data["hs"], bag_data["ts"]):
                    doc = {"text":doc_tup[0], "h":doc_tup[1], "t":doc_tup[2], "relation":"NA"}
                    doc["h"]["id"] = str(idx)
                    doc["t"]["id"] = str(idx+1)
                    idx += 2
                    f.write(json.dumps(doc)+"\n")
    
    # get pare scores
    pare_scores = get_pare_scores(data_file)
    # n,25 -> (25) by finding max for each rel
    sent_idx = 0
    for comb_data in all_bag_data :
        all_example_bags = comb_data["top_docs"]
        for bag_data in all_example_bags :
            next_sent_idx = sent_idx + len(bag_data["texts"])
            # pare_scores_best = pare_scores[sent_idx:next_sent_idx].max(dim=0).indices
            pare_scores_batch = pare_scores[sent_idx:next_sent_idx]
            useful_relations = [rel2id[x] for x in bag_data["relations"]]
            threshold = 0.5
            thresh_cross_score = torch.zeros(len(bag_data["texts"]))
            direct_sum_score = torch.zeros(len(bag_data["texts"]))
            for ur in useful_relations :
                thresh_cross_score = thresh_cross_score + (pare_scores_batch[:, ur] > threshold).float()
                direct_sum_score = direct_sum_score + pare_scores_batch[:, ur]
            max_thresh_cross = thresh_cross_score.max()
            best_txt_idx = thresh_cross_score.argmax()
            for txt in range(len(thresh_cross_score)):
                if thresh_cross_score[txt] == max_thresh_cross and direct_sum_score[txt] > direct_sum_score[best_txt_idx]:
                    best_txt_idx = txt
            
            bag_data["texts"] = [bag_data["texts"][best_txt_idx]]
            bag_data["hs"] = [bag_data["hs"][best_txt_idx]]
            bag_data["ts"] = [bag_data["ts"][best_txt_idx]]
                    



            # texts = [bag_data["texts"][pare_scores_best[i]] for i in useful_relations]
            # hs = [bag_data["hs"][pare_scores_best[i]] for i in useful_relations]
            # ts = [bag_data["ts"][pare_scores_best[i]] for i in useful_relations]
            # remove duplicates - late addition
            # (texts, hs, ts) = list(zip(*set(zip(texts, hs, ts))))
            # bag_data["texts"] = texts
            # bag_data["hs"] = hs
            # bag_data["ts"] = ts

    for comb_data in all_bag_data :
        all_example_bags = comb_data["top_docs"]
        for bag_data in all_example_bags :
            assert len(bag_data["texts"]) <= len(bag_data["relations"]), f"len texts {len(bag_data['texts'])} > len relations {len(bag_data['relations'])}"

    

    # print(pare_scores.shape)
    # print(len(bag_data["texts"]))
    # exit()
    # smaller_bag_data = { "texts": texts, "hs": hs, "ts": ts, "relations": bag_data["relations"] }
    # return smaller_bag_data


rel2id = json.load(open(REL2ID_PATH))

out_file = os.path.join(OUT_DIR, os.path.basename(LARGER_BAG_FILE).replace(".json", "_single_selected.json"))
if os.path.exists(out_file) :
    print(f"File {out_file} already exists")
    # ask to overwrite
    overwrite = input("Do you want to overwrite? (y/n): ")
    if overwrite.lower() != "y":
        print("Exiting without overwriting.")
        exit()
    else:
        print("Overwriting the file.")
        os.remove(out_file)
        print("Continuing ...")

larger_bags_examples_data = []
# load the larger bag file
with open(LARGER_BAG_FILE, "r") as f:
    for line in f:
        bag_data = json.loads(line)
        larger_bags_examples_data.append(bag_data)

# cpu_count = cpu_count()
        
best_for_each_rel(larger_bags_examples_data, rel2id)

with open(out_file, "w") as f:
    # for bag_data in tqdm(larger_bags_examples_data):
    #     # get pare scores
    #     smaller_bags = []
    #         for cur_bag in bag_data["top_docs"]:
    #             smaller_bags.append(best_for_each_rel(cur_bag, rel2id))
    #     bag_data["top_docs"] = smaller_bags
    #     # write to file
    #     f.write(json.dumps(bag_data)+"\n")         
    for bag_data in tqdm(larger_bags_examples_data):
        
        f.write(json.dumps(bag_data)+"\n")



        


