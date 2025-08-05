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
from contextlib import contextmanager

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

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

def seed_everything(seed=1234):
    """Set random seeds for reproducibility"""
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True

def get_gpu_mem_usage():
    """Get current GPU memory usage in MB"""
    device = torch.device('cuda:0')
    free, total = torch.cuda.mem_get_info(device)
    mem_used_MB = (total - free) / 1024 ** 2
    return mem_used_MB

def max_min_normalize(arr: Tensor, dim) -> Tensor:
    """Normalize tensor using min-max normalization"""
    assert len(arr.shape) == 2, "Input tensor must be 2-dimensional"
    return (arr - arr.min(dim=dim, keepdim=True).values) / (arr.max(dim=dim, keepdim=True).values - arr.min(dim=dim, keepdim=True).values)

# ============================================================================
# CONFIGURATION PARAMETERS
# ============================================================================

# Entity masking parameters
MASK = False
MASK_TOKEN = "[UNK]"  # only for bert-base-uncased
# MASK_TOKEN = "<unk>" # only for roberta-base

# Input/Output file paths
LARGER_BAG_FILE = "not_sent_sim_nyt10m_sent_give_5_bag_pare5_e5-large-v2_nonna_en_distinct_mskTrue_MAX_sent_nottune.json"
OUT_DIR = "nyt10m/"

# PARE model configuration
PARE_PRETRAIN_PATH = 'bert-base-uncased'
PARE_CKPT = "eng_re/DSRE/ckpt/bert-base-uncased_512_32_5_772_nyt10m.pth.tar"
REL2ID_PATH = "nyt10m/nyt10m_rel2id.json"

# Processing parameters
BATCH_SIZE = 16
TOPK = 5
LANG = "en"  # don't change without proper understanding

# Set random seed
seed_everything(seed=2025)

# ============================================================================
# PARE SCORE COMPUTATION
# ============================================================================

def get_pare_scores(data_file):
    """
    Compute PARE scores for relation extraction
    Args:
        data_file: Path to the data file in NYT format
    Returns:
        Tensor of shape (n, num_relations) where n is number of bags
    """
    import framework
    import encoder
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
    model_ = model2.PassageAttention(passage_encoder, len(rel2id), rel2id)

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
# SINGLE SENTENCE SELECTION FROM BAGS
# ============================================================================

def best_for_each_rel(all_bag_data, rel2id):
    """
    Select the best sentence from each bag based on PARE scores
    Args:
        all_bag_data: List of bag data containing multiple sentences per bag
        rel2id: Dictionary mapping relation names to IDs
    """
    print("Creating PARE data file for sentence selection...")
    data_file = f"pare_data_choose_best_sent_from_bag_for_sent.jsonl"
    idx = 0
    
    # Create PARE data file with all sentences from all bags
    with open(data_file, "w") as f:
        for comb_data in tqdm(all_bag_data, desc="Preparing PARE data"):
            all_example_bags = comb_data["top_docs"]
            for bag_data in all_example_bags:
                for doc_tup in zip(bag_data["texts"], bag_data["hs"], bag_data["ts"]):
                    doc = {"text": doc_tup[0], "h": doc_tup[1], "t": doc_tup[2], "relation": "NA"}
                    doc["h"]["id"] = str(idx)
                    doc["t"]["id"] = str(idx+1)
                    idx += 2
                    f.write(json.dumps(doc)+"\n")
    
    print("Computing PARE scores for sentence selection...")
    # Get PARE scores for all sentences
    pare_scores = get_pare_scores(data_file)
    
    print("Selecting best sentences from each bag...")
    # Process each bag and select the best sentence
    sent_idx = 0
    for comb_data in tqdm(all_bag_data, desc="Processing bags"):
        all_example_bags = comb_data["top_docs"]
        for bag_data in all_example_bags:
            next_sent_idx = sent_idx + len(bag_data["texts"])
            pare_scores_batch = pare_scores[sent_idx:next_sent_idx]
            
            # Get useful relations for this bag
            useful_relations = [rel2id[x] for x in bag_data["relations"]]
            threshold = 0.5
            
            # Calculate scores for each sentence
            thresh_cross_score = torch.zeros(len(bag_data["texts"]))
            direct_sum_score = torch.zeros(len(bag_data["texts"]))
            
            for ur in useful_relations:
                thresh_cross_score = thresh_cross_score + (pare_scores_batch[:, ur] > threshold).float()
                direct_sum_score = direct_sum_score + pare_scores_batch[:, ur]
            
            # Find the best sentence based on threshold crossing and direct sum
            max_thresh_cross = thresh_cross_score.max()
            best_txt_idx = thresh_cross_score.argmax()
            
            for txt in range(len(thresh_cross_score)):
                if (thresh_cross_score[txt] == max_thresh_cross and 
                    direct_sum_score[txt] > direct_sum_score[best_txt_idx]):
                    best_txt_idx = txt
            
            # Keep only the best sentence
            bag_data["texts"] = [bag_data["texts"][best_txt_idx]]
            bag_data["hs"] = [bag_data["hs"][best_txt_idx]]
            bag_data["ts"] = [bag_data["ts"][best_txt_idx]]
            
            sent_idx = next_sent_idx

    # Validate the results
    print("Validating results...")
    for comb_data in all_bag_data:
        all_example_bags = comb_data["top_docs"]
        for bag_data in all_example_bags:
            assert len(bag_data["texts"]) <= len(bag_data["relations"]), \
                f"len texts {len(bag_data['texts'])} > len relations {len(bag_data['relations'])}"

# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("HYDRE SINGLE SENTENCE SELECTION - ENGLISH")
    print("=" * 60)
    
    start_time = time.time()
    
    # ========================================================================
    # LOAD RELATION MAPPING
    # ========================================================================
    
    print("Loading relation mapping...")
    rel2id = json.load(open(REL2ID_PATH))
    
    # ========================================================================
    # SETUP OUTPUT FILE
    # ========================================================================
    
    out_file = os.path.join(OUT_DIR, os.path.basename(LARGER_BAG_FILE).replace(".json", "_single_selected.json"))
    
    if os.path.exists(out_file):
        print(f"File {out_file} already exists")
        overwrite = input("Do you want to overwrite? (y/n): ")
        if overwrite.lower() != "y":
            print("Exiting without overwriting.")
            exit()
        else:
            print("Overwriting the file.")
            os.remove(out_file)
            print("Continuing ...")
    
    # ========================================================================
    # LOAD INPUT DATA
    # ========================================================================
    
    print("Loading larger bag file...")
    larger_bags_examples_data = []
    with open(LARGER_BAG_FILE, "r") as f:
        for line in tqdm(f, desc="Loading bag data"):
            bag_data = json.loads(line)
            larger_bags_examples_data.append(bag_data)
    
    print(f"Loaded {len(larger_bags_examples_data)} bag examples")
    
    # ========================================================================
    # PROCESS BAGS - SELECT BEST SENTENCES
    # ========================================================================
    
    print("Processing bags to select best sentences...")
    best_for_each_rel(larger_bags_examples_data, rel2id)
    
    # ========================================================================
    # SAVE RESULTS
    # ========================================================================
    
    print("Saving results...")
    with open(out_file, "w") as f:
        for bag_data in tqdm(larger_bags_examples_data, desc="Writing results"):
            f.write(json.dumps(bag_data)+"\n")
    
    print(f"Results saved to: {out_file}")
    print(f"Total processing time: {time.time() - start_time:.2f} seconds")
    print("=" * 60)
    print("SINGLE SENTENCE SELECTION COMPLETED SUCCESSFULLY!")
    print("=" * 60)



        


