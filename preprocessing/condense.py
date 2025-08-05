import json

file1 = "/home/cse/btech/cs1210559/scratch/datasets/nyt10m/nyt10m_train_single_bag.json"

with open(file1, 'r') as f:
    data = f.readlines()

data = [json.loads(x) for x in data]

# text, h : {name, pos, id} , t : {name, pos, id}, relation
idx = 0
out_data = []
for d in data :
    d["hpos"] = d["h"]["pos"]
    d["tpos"] = d["t"]["pos"]
    hname = d["text"][d["hpos"][0]:d["hpos"][1]]
    hobj = {"h" : {"name" : hname, "pos" : d["hpos"], "id" : str(idx)}}
    tname = d["text"][d["tpos"][0]:d["tpos"][1]]
    idx += 1
    tobj = {"t" : {"name" : tname, "pos" : d["tpos"], "id" : str(idx)}}
    idx += 1
    for r in d["relations"] :
        out_data.append({"text" : d["text"], "h" : hobj["h"], "t" : tobj["t"], "relation" : r})

with open("nyt10m_train_single_condensed.jsonl", 'w') as f:
    for d in out_data:
        f.write(json.dumps(d) + "\n")