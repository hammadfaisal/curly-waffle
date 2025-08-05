import sys
import json
#from pre_bertscore.utils import get_tokenizer
from tqdm import tqdm
from collections import defaultdict
import numpy as np
import os, sys, pdb
import time
from torch import Tensor
import copy
from transformers import AutoTokenizer, AutoModel, AutoModelForTokenClassification
#from sentence_transformers import SentenceTransformer
#from pre_bertscore import score
from multiprocessing import Pool, cpu_count

from transformers import pipeline

import random
import torch
#from FlagEmbedding import BGEM3FlagModel

# changeable parameters
MASK = True
MASK_TOKEN = "[UNK]" # only for bert-base-uncased
# MASK_TOKEN = "<unk>" # only for roberta-base

LANG = sys.argv[1]
PATH = "trans_nyt_format/{}_train.txt".format(LANG)
QUERY_PATH = "nyt10m/benchmark/{}_final.jsonl".format(LANG)

OUT_DIR = "bags_data_{}_transtrain".format(LANG)
# RETRIEVAL_MODEL_NAME = 'BAAI/bge-m3'
# ret_model = BGEM3FlagModel('BAAI/bge-m3',  use_fp16=True)
# ret_model_hidden_size = 1024
#RETRIEVAL_MODEL_NAME = "intfloat/e5-large-v2"
RETRIEVAL_MODEL_NAME = "SemanticFalse"
#ret_model = SentenceTransformer(RETRIEVAL_MODEL_NAME)
ret_model = None
ret_model_hidden_size = 1024

PARE_TOP_FILE = "preds_top5/pred_{}_top5.txt".format(LANG)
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
    print(test_file)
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

def average_pool(last_hidden_states: Tensor,
                 attention_mask: Tensor) -> Tensor:
    last_hidden = last_hidden_states.masked_fill(~attention_mask[..., None].bool(), 0.0)
    return last_hidden.sum(dim=1) / attention_mask.sum(dim=1)[..., None]

def max_min_normalize(arr: Tensor, dim) -> Tensor:
    assert len(arr.shape) == 2, "Input tensor must be 2-dimensional"

    return (arr - arr.min(dim=dim, keepdim=True).values) / (arr.max(dim=dim, keepdim=True).values - arr.min(dim=dim, keepdim=True).values)

# Function to compute BERTScore for all queries and document sets
# doc_bags is a list
# queries is a bag too
def compute_bertscore_for_query(queries, doc_bags):
    assert type(doc_bags) == list
    print("Computing BERTScore for all queries and document sets...")

    # For each set of documents, calculate BERTScores
    train_sents = []
    data_file = f"pare_data_"+LANG+"_example_bags.txt"
    print(data_file)
    idx = 0

    # doc_bags ids changed
    with open(data_file, "w") as f:
        for doc_set in doc_bags:
            rels = doc_set["relations"]
            hid = str(idx)
            tid = str(idx+1)
            idx += 2
            train_sents.append(" ".join(doc_set["texts"]))
            for doc_tup in zip(doc_set["texts"], doc_set["hs"], doc_set["ts"]):
                doc = {"text":doc_tup[0], "h":doc_tup[1], "t":doc_tup[2]}
                
                doc["h"]["id"] = hid
                doc["t"]["id"] = tid
                # train_sents.append(doc_tup[0])
                # h non unique for bags
                for rel in rels:
                    doc["relation"] = rel
                    f.write(json.dumps(doc)+"\n")
                    # doc["h"]["id"] = str(idx)
                    # idx += 1
                    # doc["t"]["id"] = str(idx)
                    # idx += 1
                    # f.write(json.dumps({"text":doc, "h":doc_set["h"], "t":doc_set["t"], "relation":rel})+"\n")
                
                # train_sents.append(doc)
                # cur_h = doc_set["h"]
                # cur_t = doc_set["t"]
                # cur_h["id"] = str(idx)
                # idx += 1
                # cur_t["id"] = str(idx)
                # idx += 1
                # f.write(json.dumps({"text":doc, "h":doc_set["h"], "t":doc_set["t"], "relation":"NA"})+"\n")
    
    pare_scores = get_pare_scores(data_file)

    # print(pare_scores)
    print("Pare scores shape: ",pare_scores.shape)
    # pare_scores = max_min_normalize(pare_scores, dim =0)
    # save pare_scores to file
    torch.save(pare_scores, "pare_scores_"+LANG+"_notnorm_example_bags.pt")
    # exit(0)
    # pare_scores = torch.load("pare_scores_en_notnorm_example_bags.pt")
    # pare_scores = max_min_normalize(pare_scores, dim =0)

    print(len(train_sents), len(doc_bags))
    # print(train_sents[:5])
    import pickle

    # if MASK:
        # tslen = len(train_sents)
        # train_sents = train_sents+queries
        # tokenizer_ner = AutoTokenizer.from_pretrained("dslim/bert-base-NER")
        # model_ner = AutoModelForTokenClassification.from_pretrained("dslim/bert-base-NER")
        # ner = pipeline('ner', model=model_ner, tokenizer=tokenizer_ner, device=0)
        # for i in tqdm(range(0, len(train_sents), BATCH_SIZE), desc="Masking entities"):
        #     batch = train_sents[i:i+BATCH_SIZE]
        #     ner_res = ner(batch, batch_size=BATCH_SIZE)
        #     for j in range(len(batch)):
        #         # mask entities
        #         idxs = []
        #         for ent in ner_res[j]:
        #             assert (ent["entity"] != "O")
        #             idxs.append((ent["start"], ent["end"]))
        #         sorted(idxs, key=lambda x: x[0])
        #         diff =0
        #         sent = batch[j]
        #         for idx in idxs:
        #             start = idx[0]+diff
        #             end = idx[1]+diff
        #             sent = sent[:start] + MASK_TOKEN + sent[end:]
        #             diff += len(MASK_TOKEN) - (end-start)
        #         train_sents[i+j] = sent
        # queries = train_sents[tslen:]
        # train_sents = train_sents[:tslen]
        # print(train_sents[:5])
        # with open(f"all_ent_bags_{MASK_TOKEN}_masked_train_sents.pkl", "rb") as f:
        #     # load train_sents from file
        #     train_sents = pickle.load(f)
        # with open(f"all_ent_bags_{MASK_TOKEN}_masked_queries.pkl", "rb") as f:
        #     # load queries from file
        #     queries = pickle.load(f)

    # with open(f"all_ent_bags_{MASK_TOKEN}_masked_train_sents.pkl", "wb") as f:
    #     pickle.dump(train_sents, f)
    # with open(f"all_ent_bags_{MASK_TOKEN}_masked_queries.pkl", "wb") as f:
    #     pickle.dump(queries, f)
    # exit(0)

    # query_pref = "query: "
    # # query_pref = ""
    # # passage_pref = "passage: "
    # train_sents = [(query_pref + sent) for sent in train_sents]
    # queries = [(query_pref + sent) for sent in queries]
    
    # # model = SentenceTransformer(RETRIEVAL_MODEL_NAME)

    # query_embs = np.zeros((len(queries), ret_model_hidden_size))
    # # query_embs = torch.zeros((len(queries), 768))
    # for i in tqdm(range(0, len(queries), BATCH_SIZE), desc="Computing query embeddings"):
    #     batch = queries[i:i+BATCH_SIZE]
    #     query_embs[i:i+BATCH_SIZE] = ret_model.encode(batch, normalize_embeddings=True)

        # query_batch_dict = tokenizer(batch, padding=True, truncation=True, return_tensors="pt", max_length=512)
        # query_embs[i:i+BATCH_SIZE] = average_pool(model(**query_batch_dict).last_hidden_state, query_batch_dict["attention_mask"])
        # query_embs[i:i+BATCH_SIZE] = ret_model.encode(batch, max_length=512, batch_size=BATCH_SIZE, return_dense=True)["dense_vecs"]
        
    
    # all_query_scores = score(cands=train_sents, refs=queries, verbose=True, device='cuda:0', batch_size=BATCH_SIZE, model_type=MODEL_NAME)
    sent_scores = torch.zeros((len(queries), len(train_sents)))
    avg_R_scores = torch.zeros((len(queries), len(doc_bags), 25))
    best_indx_in_bag = torch.zeros((len(queries), len(doc_bags), 25), dtype=torch.long)

    
    # for j in tqdm(range(0,len(train_sents), BATCH_SIZE), desc="Computing scores"):
    #     # t1 = time.time()
    #     batch = train_sents[j:j+BATCH_SIZE]
    #     all_query_scores = ret_model.encode(batch, normalize_embeddings=True)

    #     # all_query_scores = ret_model.encode(batch, max_length=512, batch_size=BATCH_SIZE, return_dense=True)["dense_vecs"]
    #     # print("Time taken for batch: ", time.time()-t1)
    #     # Average the F1 scores (which represents the overall BERTScore) over the documents in this set
    #     sent_scores[:, j:j+BATCH_SIZE] = torch.tensor(query_embs @ all_query_scores.T)
    #         # Store the average F1 score for this set
    # # sent_scores = score(cands=train_sents, refs=queries, verbose=True, device='cuda:0', batch_size=BATCH_SIZE, model_type=MODEL_NAME)


    sent_scores = max_min_normalize(sent_scores, dim = 1).repeat_interleave(25, dim=1).view(len(queries), len(train_sents), 25)

    # sent_scores = sent_scores + pare_scores
    sent_scores = sent_scores + pare_scores
    print("after adding pare scores, sent_scores shape: ", sent_scores.shape)

    # Average the F1 scores (which represents the overall BERTScore) over the documents in this set
    # last_idx = 0
    # for i, doc_set in enumerate(tqdm(doc_bags, desc="Aggregating BERTScores")):
    #     idx = last_idx + len(doc_set["texts"])
    #     # idx = 
    #     # avg_R_scores[:, i] = torch.max(sent_scores[:,last_idx:idx], axis=1).values
    #     max_res = torch.max(sent_scores[:,last_idx:idx,:], axis=1)
    #     avg_R_scores[:, i, :] = max_res.values
    #     best_indx_in_bag[:, i, :] = max_res.indices
    #     last_idx = idx
        # Store the average F1 score for this set
    
    # return avg_R_scores, best_indx_in_bag

    return sent_scores

# Function to get top-k sets for each query based on  bertscore
# input : query sentences, document_bags, k
def best_for_a_slot(bert_scores, j, gr_id, doc_bags, rel):
    sorted_sets = sorted(enumerate(bert_scores[j,:, gr_id]), key=lambda x: x[1], reverse=True)

    # take top 1 of all rels
    # return sorted_sets[:k]
    
    for s in sorted_sets:
        flag = 0
        for r in doc_bags[s[0]]["relations"]:
            if r == rel:
                flag = 1
                break
        if flag == 1:
            return s[0]
    return None

# Function to get top-k sets for each query based on  bertscore
# input : query sentences, document_bags, k

def retrieve_top_k_sets_helper1(queries, doc_bags, k, idpredrep, rel2id, idx):
    bert_scores = compute_bertscore_for_query(queries, doc_bags)
    torch.save(bert_scores, f"bert_scores_{LANG}_{os.path.basename(RETRIEVAL_MODEL_NAME)}_{MASK}_{idx}_sent_bag_prompt.pt")
    # torch.save(best_idx, f"best_idx_en_{os.path.basename(RETRIEVAL_MODEL_NAME)}_{MASK}_{idx}_sent.pt")


def retrieve_top_k_sets_helper2(queries, doc_bags, k, idpredrep, rel2id, idx):
    #pdb.set_trace()
    top_sets_per_query = {}
    all_sents = []

    # bert_scores, best_idx = compute_bertscore_for_query(queries, doc_bags)
    # # torch.save(bert_scores, f"bert_scores_en_{os.path.basename(RETRIEVAL_MODEL_NAME)}_dense_{MASK}.pt")
    # # torch.save(best_idx, f"best_idx_en_{os.path.basename(RETRIEVAL_MODEL_NAME)}_dense_{MASK}.pt")
    # torch.save(bert_scores, f"bert_scores_en_sem_score_only.pt")
    # torch.save(best_idx, f"best_idx_en_sem_score_only.pt")

    # print(best_idx.shape)
    # exit(0)
    id2rel = {v: k for k, v in rel2id.items()}
    bert_scores = torch.load(f"bert_scores_{LANG}_{os.path.basename(RETRIEVAL_MODEL_NAME)}_{MASK}_{idx}_sent_bag_prompt.pt")
    # best_idx = torch.load(f"best_idx_en_{os.path.basename(RETRIEVAL_MODEL_NAME)}_{MASK}_{idx}_sent.pt")
    # choose k best for each j,gr pair parallely and solve conflicts sequentially
    sort_order = []
    for j, query in enumerate(tqdm(queries, desc="Preprocess for Retrieving top-k sets")):
        for gr in idpredrep[j]:
            if gr not in rel2id:
                print("Relation not found in rel2id")
            gr_id = rel2id[gr]
            sort_order.append((j, gr_id))

    start_time = time.time()
    
    with Pool(cpu_count()) as p:
        results = p.starmap(best_for_a_slot, [( bert_scores, j, gr_id, doc_bags,id2rel[gr_id]) for j, gr_id in sort_order])

    print("Time taken for parallel processing: ", time.time()-start_time)

    print("Results shape: ", len(results))
    # exit(0)

    for j, query in enumerate(tqdm(queries, desc="Retrieving top-k sets")):
        top_sets = []
        for j2, gr in enumerate(idpredrep[j]):
            if gr not in rel2id:
                print("Relation not found in rel2id")
            gr_id = rel2id[gr]
            best_bag_idx  = results[j*k+j2]
            # sent = doc_bags[best_bag_idx]["texts"][best_idx[j, best_bag_idx, gr_id]]
            # bag_dict = doc_bags[best_bag_idx]
            # bg = {"text": sent, "relations": doc_bags[best_bag_idx]["relations"], "h": doc_bags[best_bag_idx]["hs"][best_idx[j, best_bag_idx, gr_id]], "t": doc_bags[best_bag_idx]["ts"][best_idx[j, best_bag_idx, gr_id]]}
            bg = copy.deepcopy(doc_bags[best_bag_idx])
            top_sets.append(bg)
        try:
            assert len(top_sets) == k, f"Top sets length mismatch: {len(top_sets)} != {k}"
        except:
            pdb.set_trace()
        all_sents.append(top_sets)
    #pdb.set_trace()
    return all_sents


def retrieve_top_k_sets(queries, doc_bags, k, idpredrep, rel2id):
    all_sents = []
    # split queries into batches of size 1000
    batch_size = 1000
    # for i in tqdm(range(0, len(queries), batch_size), desc="Splitting queries into batches"):
    #    batch_queries = queries[i:i+batch_size]
    #    batch_idpredrep = idpredrep[i:i+batch_size]
    #    retrieve_top_k_sets_helper1(batch_queries, doc_bags, k, batch_idpredrep, rel2id, i)
    # exit(0)
    for i in tqdm(range(0, len(queries), batch_size), desc="Splitting queries into batches"):
        batch_queries = queries[i:i+batch_size]
        batch_idpredrep = idpredrep[i:i+batch_size]
        all_sents.extend(retrieve_top_k_sets_helper2(batch_queries, doc_bags, k, batch_idpredrep, rel2id,i))
    return all_sents
    


# create bags, bag dict kiey = ["texts", "relations", "h", "t"], h is dict with keys ["name", "pos", "id"], t is dict with keys ["name", "pos", "id"]
train_bags = {}
done_sent = set()
tokenizer = AutoTokenizer.from_pretrained(PARE_PRETRAIN_PATH)
start_time = time.time()

en_train_data = []
# bad_eps = set()
# with open(PATH, "r") as f:
#     lines = f.readlines()
#     for i,line in tqdm(enumerate(lines)):
#         line = line.strip()
#         inst = json.loads(line)
#         if len(tokenizer.encode(inst["text"])) >8000:
#             bad_eps.add(inst["h"]["id"] + "$" + inst["t"]["id"])
#         en_train_data.append(inst)
# print(len(en_train_data), len(bad_eps))
# # remove bad eps
# en_train_data = [inst for inst in en_train_data if (inst["h"]["id"] + "$" + inst["t"]["id"]) not in bad_eps]

# print("Time taken to read data: ", time.time()-start_time)
# print("Smaller data size: ", len(en_train_data))

        



with open(PATH, "r") as f:
    lines = f.readlines()
    for i,line in tqdm(enumerate(lines)):
        line = line.strip()
        inst = json.loads(line)
        en_train_data.append(inst)
en_train_data = [x for x in en_train_data if len(tokenizer.encode(x["text"])) <= 500]

query_whole = []

with open(QUERY_PATH, "r") as f:
    lines = f.readlines()
    #random.shuffle(lines)
    for i,line in tqdm(enumerate(lines)):
        line = line.strip()
        inst = json.loads(line)
        query_whole.append(inst)





for sent in query_whole:
    # for sent in inst["bag"]:
    if len(tokenizer.encode(sent["text"])) > 500:
        print("Query too long, exiting")
        print(sent)
        exit(0)


for inst in tqdm(en_train_data, desc="Creating bags"):
    # check if text fits in bert
    
    bag_id = inst["h"]["id"] + "$" + inst["t"]["id"]
    if bag_id not in train_bags:
        train_bags[bag_id] = {"texts":[], "relations":[], "hs":[], "ts":[]}
        # train_bags[bag_id] = []
    if inst["text"]+bag_id not in done_sent:
        train_bags[bag_id]["texts"].append(inst["text"])
        train_bags[bag_id]["ts"].append(inst["t"])
        train_bags[bag_id]["hs"].append(inst["h"])
        done_sent.add(inst["text"]+bag_id)
    
    
    if inst["relation"] not in train_bags[bag_id]["relations"]:
        train_bags[bag_id]["relations"].append(inst["relation"])




idpredrep = [[] for i in range(len(query_whole))]
with open(PARE_TOP_FILE, "r") as f:
    for line in f:
        d = json.loads(line)
        idpredrep[int(d["entpair"][0])//2].append((d["relation"], d["score"]))

for i in range(len(query_whole)):
    idpredrep[i] = [x[0] for x in sorted(idpredrep[i], key=lambda x: x[1], reverse=True)]
    idpredrep[i] = idpredrep[i][:TOPK]

# convert train_bags to list of values
train_bags_1 = list(train_bags.values())
# remove NA relation bags
train_bags = []
ct1 = 0
ct2 = 0
for bag in train_bags_1:
    if "NA" in bag["relations"]:
        if (len(bag["relations"]) == 1):
           ct1 += 1
        else:
            ct2 += 1
    if "NA" not in bag["relations"]:
        train_bags.append(bag)


# make query sent bags
query_sents = [x["text"] for x in query_whole]


print(len(train_bags), ct1, ct2)
import copy
train_bags_copy = copy.deepcopy(train_bags)
query_sents_copy = copy.deepcopy(query_sents)

import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
top_5_sets = retrieve_top_k_sets(query_sents_copy, train_bags_copy, k = TOPK, idpredrep=idpredrep, rel2id=json.load(open("nyt10m/nyt10m_rel2id.json")))

# put bags in place of indices
expanded_top_5_sets = top_5_sets
#pdb.set_trace()
# for i in range(len(query_sent)):
#     expanded_top_5_sets.append([train_bags[doc_id] for doc_id in top_5_sets[i]])
os.makedirs(OUT_DIR, exist_ok=True)
with open(os.path.join(OUT_DIR,f"sent_give_{TOPK}_bag_pare5_{os.path.basename(RETRIEVAL_MODEL_NAME)}_nonna_en_distinct_msk{MASK}_MAX_sent_nottune.json"), "w") as f_w:
    for i in range(len(query_whole)):
        f_w.write(json.dumps({"query":query_whole[i], "top_docs":expanded_top_5_sets[i]})+"\n")




