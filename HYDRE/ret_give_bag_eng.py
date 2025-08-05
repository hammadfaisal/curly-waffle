import sys
import json
from tqdm import tqdm
from collections import defaultdict
import numpy as np
import os
import time
from torch import Tensor
import copy
from transformers import AutoTokenizer, AutoModel, AutoModelForTokenClassification
from sentence_transformers import SentenceTransformer
from multiprocessing import Pool, cpu_count
from transformers import pipeline
import random
import torch

# ============================================================================
# CONFIGURATION PARAMETERS
# ============================================================================

# Entity masking parameters
MASK = True
MASK_TOKEN = "[UNK]"  # only for bert-base-uncased
# MASK_TOKEN = "<unk>" # only for roberta-base

# File paths - UPDATE THESE PATHS ACCORDING TO YOUR SETUP
PATH = "/nyt10m/train_flattened_nyt10m.jsonl"
FILTERED_PATH = "/nyt10m/filtered_train_flattened_nyt10m.txt"
QUERY_PATH = "/nyt10m/sampled_grouped_nyt10m.jsonl"
OUT_DIR = "/nyt10m"

# Retrieval model configuration
RETRIEVAL_MODEL_NAME = "intfloat/e5-large-v2"
ret_model = SentenceTransformer(RETRIEVAL_MODEL_NAME)
ret_model_hidden_size = 1024

# PARE model configuration
PARE_TOP_FILE = "/nyt10m/prediction_non_na_all_rels.txt"
PARE_PRETRAIN_PATH = 'bert-base-uncased'
PARE_CKPT = "/eng_re/DSRE/ckpt/bert-base-uncased_512_32_5_772_nyt10m.pth.tar"
REL2ID_PATH = "/nyt10m/nyt10m_rel2id.json"

# Processing parameters
BATCH_SIZE = 16
TOPK = 5
LANG = "en"  # don't change without proper understanding

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def seed_everything(seed=1234):
    """Set random seeds for reproducibility"""
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True

seed_everything(seed=2025)

def get_gpu_mem_usage():
    """Get current GPU memory usage in MB"""
    device = torch.device('cuda:0')
    free, total = torch.cuda.mem_get_info(device)
    mem_used_MB = (total - free) / 1024 ** 2
    return mem_used_MB

def average_pool(last_hidden_states: Tensor, attention_mask: Tensor) -> Tensor:
    """Average pooling over hidden states"""
    last_hidden = last_hidden_states.masked_fill(~attention_mask[..., None].bool(), 0.0)
    return last_hidden.sum(dim=1) / attention_mask.sum(dim=1)[..., None]

def max_min_normalize(arr: Tensor, dim) -> Tensor:
    """Normalize tensor using min-max normalization"""
    assert len(arr.shape) == 2, "Input tensor must be 2-dimensional"
    return (arr - arr.min(dim=dim, keepdim=True).values) / (arr.max(dim=dim, keepdim=True).values - arr.min(dim=dim, keepdim=True).values)

# ============================================================================
# PARE SCORE COMPUTATION
# ============================================================================

def get_pare_scores(data_file):
    """
    Compute PARE scores for relation extraction
    Returns: (n, num_relations) tensor of scores
    """
    import framework
    import encoder
    import model1
    import model2 

    pretrain_path = PARE_PRETRAIN_PATH
    train_file = data_file
    val_file = data_file
    test_file = data_file
    rel2id_file = REL2ID_PATH
    ckpt = PARE_CKPT

    rel2id = json.load(open(rel2id_file))

    # Define the passage encoder
    passage_encoder = encoder.PassageEncoder(
        pretrain_path=pretrain_path,
        batch_size=BATCH_SIZE,
        mask_entity=False,
    )

    # Define the model
    model_ = model1.PassageAttention(passage_encoder, len(rel2id), rel2id)

    framework_ = framework.PassageRE(
        model=model_,
        train_path=train_file,
        val_path=val_file,
        test_path=test_file,
        ckpt=ckpt,
        batch_size=BATCH_SIZE,
        max_epoch=10,
        lr=1e-5,
        weight_decay=1e-5,
        opt='adamw',
        warmup_step=30000 // BATCH_SIZE,
        devices=[0]
    )

    framework_.load_state_dict(torch.load(ckpt, map_location='cuda:0')['state_dict'])
    thresholds = 0.5
    result = framework_.eval_model(framework_.test_loader, threshold=thresholds, return_full=True)
    print(len(result), len(result)//(len(rel2id)-1))
    
    scores = torch.zeros((len(result)//(len(rel2id)-1), len(rel2id)))
    for i, res in enumerate(result):
        idx = int(res["entpair"][0])//2
        res_idx = res["relation"]
        scores[idx][res_idx] = res["score"]
    return scores

# ============================================================================
# BERTSCORE COMPUTATION
# ============================================================================

def compute_bertscore_for_query(queries, doc_bags):
    """
    Compute BERTScore for all queries and document sets
    Args:
        queries: List of query sentences
        doc_bags: List of document bags
    Returns:
        Tensor of shape (len(queries), len(doc_bags), num_relations)
    """
    assert type(doc_bags) == list
    print("Computing BERTScore for all queries and document sets...")

    # Prepare training sentences and create PARE data file
    train_sents = []
    data_file = f"pare_data_{LANG}_example_bags.jsonl"
    idx = 0

    # Create PARE data file
    with open(data_file, "w") as f:
        for doc_set in doc_bags:
            rels = doc_set["relations"]
            hid = str(idx)
            tid = str(idx+1)
            idx += 2
            train_sents.append(" ".join(doc_set["texts"]))
            for doc_tup in zip(doc_set["texts"], doc_set["hs"], doc_set["ts"]):
                doc = {"text": doc_tup[0], "h": doc_tup[1], "t": doc_tup[2]}
                doc["h"]["id"] = hid
                doc["t"]["id"] = tid
                for rel in rels:
                    doc["relation"] = rel
                    f.write(json.dumps(doc)+"\n")
    
    # Compute PARE scores
    pare_scores = get_pare_scores(data_file)
    print("PARE scores shape: ", pare_scores.shape)
    
    # Save PARE scores for later use
    torch.save(pare_scores, f"pare_scores_{LANG}_notnorm_example_bags.pt")

    print(len(train_sents), len(doc_bags))

    # Initialize score tensors
    sent_scores = torch.zeros((len(queries), len(train_sents)))
    
    # Normalize and reshape scores
    sent_scores = max_min_normalize(sent_scores, dim=1).repeat_interleave(25, dim=1).view(len(queries), len(train_sents), 25)
    
    # Add PARE scores
    sent_scores = sent_scores + pare_scores
    print("After adding PARE scores, sent_scores shape: ", sent_scores.shape)

    return sent_scores

# ============================================================================
# TOP-K RETRIEVAL FUNCTIONS
# ============================================================================

def best_for_a_slot(bert_scores, j, gr_id, doc_bags, rel):
    """
    Find the best document bag for a specific query-relation pair
    """
    sorted_sets = sorted(enumerate(bert_scores[j, :, gr_id]), key=lambda x: x[1], reverse=True)
    
    for s in sorted_sets:
        flag = 0
        for r in doc_bags[s[0]]["relations"]:
            if r == rel:
                flag = 1
                break
        if flag == 1:
            return s[0]
    return None

def retrieve_top_k_sets_helper1(queries, doc_bags, k, idpredrep, rel2id, idx):
    """Helper function to compute and save BERT scores"""
    bert_scores = compute_bertscore_for_query(queries, doc_bags)
    torch.save(bert_scores, f"bert_scores_{LANG}_{os.path.basename(RETRIEVAL_MODEL_NAME)}_{MASK}_{idx}_sent_bag_prompt.pt")

def retrieve_top_k_sets_helper2(queries, doc_bags, k, idpredrep, rel2id, idx):
    """Helper function to retrieve top-k sets using pre-computed scores"""
    all_sents = []
    id2rel = {v: k for k, v in rel2id.items()}
    
    # Load pre-computed BERT scores
    bert_scores = torch.load(f"bert_scores_{LANG}_{os.path.basename(RETRIEVAL_MODEL_NAME)}_{MASK}_{idx}_sent_bag_prompt.pt")
    
    # Prepare arguments for parallel processing
    sort_order = []
    for j, query in enumerate(tqdm(queries, desc="Preprocess for Retrieving top-k sets")):
        for gr in idpredrep[j]:
            if gr not in rel2id:
                print("Relation not found in rel2id")
                continue
            gr_id = rel2id[gr]
            sort_order.append((j, gr_id))

    # Parallel processing using multiprocessing
    start_time = time.time()
    with Pool(cpu_count()) as p:
        results = p.starmap(best_for_a_slot, [(bert_scores, j, gr_id, doc_bags, id2rel[gr_id]) for j, gr_id in sort_order])
    print("Time taken for parallel processing: ", time.time()-start_time)

    # Assemble top-k sets
    for j, query in enumerate(tqdm(queries, desc="Retrieving top-k sets")):
        top_sets = []
        for j2, gr in enumerate(idpredrep[j]):
            if gr not in rel2id:
                print("Relation not found in rel2id")
                continue
            gr_id = rel2id[gr]
            best_bag_idx = results[j*k+j2]
            bg = copy.deepcopy(doc_bags[best_bag_idx])
            top_sets.append(bg)
        
        assert len(top_sets) == k, f"Top sets length mismatch: {len(top_sets)} != {k}"
        all_sents.append(top_sets)
    
    return all_sents

def retrieve_top_k_sets(queries, doc_bags, k, idpredrep, rel2id):
    """
    Main function to retrieve top-k document sets for each query
    """
    all_sents = []
    batch_size = 1000
    
    # First, compute and save BERT scores for all batches
    print("Computing BERT scores for all batches...")
    for i in tqdm(range(0, len(queries), batch_size), desc="Computing BERT scores"):
        batch_queries = queries[i:i+batch_size]
        batch_idpredrep = idpredrep[i:i+batch_size]
        retrieve_top_k_sets_helper1(batch_queries, doc_bags, k, batch_idpredrep, rel2id, i)
    
    # Then, retrieve top-k sets using pre-computed scores
    print("Retrieving top-k sets using pre-computed scores...")
    for i in tqdm(range(0, len(queries), batch_size), desc="Retrieving top-k sets"):
        batch_queries = queries[i:i+batch_size]
        batch_idpredrep = idpredrep[i:i+batch_size]
        all_sents.extend(retrieve_top_k_sets_helper2(batch_queries, doc_bags, k, batch_idpredrep, rel2id, i))
    
    return all_sents

# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    # ========================================================================
    # DATA LOADING AND PREPROCESSING
    # ========================================================================
    
    print("=" * 60)
    print("HYDRE RETRIEVAL SYSTEM - ENGLISH")
    print("=" * 60)
    
    # Initialize tokenizer
    tokenizer = AutoTokenizer.from_pretrained(PARE_PRETRAIN_PATH)
    start_time = time.time()

    # Load training data
    print("Loading training data...")
    en_train_data = []
    with open(FILTERED_PATH, "r") as f:
        lines = f.readlines()
        for i, line in tqdm(enumerate(lines), desc="Loading training data"):
            line = line.strip()
            inst = json.loads(line)
            en_train_data.append(inst)

    # Load query data
    print("Loading query data...")
    query_whole = []
    with open(QUERY_PATH, "r") as f:
        lines = f.readlines()
        for i, line in tqdm(enumerate(lines), desc="Loading queries"):
            line = line.strip()
            inst = json.loads(line)
            query_whole.append(inst)

    # Validate query lengths
    print("Validating query lengths...")
    for sent in query_whole:
        if len(tokenizer.encode(sent["text"])) > 500:
            print("Query too long, exiting")
            print(sent)
            exit(0)

    # ========================================================================
    # CREATE DOCUMENT BAGS
    # ========================================================================
    
    print("Creating document bags...")
    train_bags = {}
    done_sent = set()

    for inst in tqdm(en_train_data, desc="Creating bags"):
        bag_id = inst["h"]["id"] + "$" + inst["t"]["id"]
        if bag_id not in train_bags:
            train_bags[bag_id] = {"texts": [], "relations": [], "hs": [], "ts": []}
        
        if inst["text"] + bag_id not in done_sent:
            train_bags[bag_id]["texts"].append(inst["text"])
            train_bags[bag_id]["ts"].append(inst["t"])
            train_bags[bag_id]["hs"].append(inst["h"])
            done_sent.add(inst["text"] + bag_id)
        
        if inst["relation"] not in train_bags[bag_id]["relations"]:
            train_bags[bag_id]["relations"].append(inst["relation"])

    # ========================================================================
    # LOAD PARE PREDICTIONS
    # ========================================================================
    
    print("Loading PARE predictions...")
    idpredrep = [[] for i in range(len(query_whole))]
    with open(PARE_TOP_FILE, "r") as f:
        for line in f:
            d = json.loads(line)
            idpredrep[int(d["entpair"][0])//2].append((d["relation"], d["score"]))

    # Sort and take top-k predictions
    for i in range(len(query_whole)):
        idpredrep[i] = [x[0] for x in sorted(idpredrep[i], key=lambda x: x[1], reverse=True)]
        idpredrep[i] = idpredrep[i][:TOPK]

    # ========================================================================
    # FILTER DOCUMENT BAGS
    # ========================================================================
    
    print("Filtering document bags...")
    train_bags_1 = list(train_bags.values())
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

    print(f"Total bags: {len(train_bags)}, NA-only bags: {ct1}, Mixed bags: {ct2}")

    # ========================================================================
    # PREPARE QUERIES
    # ========================================================================
    
    query_sents = [x["text"] for x in query_whole]
    train_bags_copy = copy.deepcopy(train_bags)
    query_sents_copy = copy.deepcopy(query_sents)

    # ========================================================================
    # RETRIEVAL EXECUTION
    # ========================================================================
    
    print("Starting retrieval process...")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    
    # Execute retrieval
    top_5_sets = retrieve_top_k_sets(
        query_sents_copy, 
        train_bags_copy, 
        k=TOPK, 
        idpredrep=idpredrep, 
        rel2id=json.load(open(REL2ID_PATH))
    )

    # ========================================================================
    # SAVE RESULTS
    # ========================================================================
    
    print("Saving results...")
    expanded_top_5_sets = top_5_sets
    os.makedirs(OUT_DIR, exist_ok=True)
    
    output_file = os.path.join(OUT_DIR, f"sent_give_{TOPK}_bag_pare5_{os.path.basename(RETRIEVAL_MODEL_NAME)}_nonna_en_distinct_msk{MASK}_MAX_sent_nottune.json")
    
    with open(output_file, "w") as f_w:
        for i in range(len(query_whole)):
            f_w.write(json.dumps({"query": query_whole[i], "top_docs": expanded_top_5_sets[i]}) + "\n")

    print(f"Results saved to: {output_file}")
    print(f"Total processing time: {time.time() - start_time:.2f} seconds")
    print("=" * 60)
    print("RETRIEVAL COMPLETED SUCCESSFULLY!")
    print("=" * 60)




