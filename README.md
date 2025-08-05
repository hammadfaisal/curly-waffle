#Data preprocessing
1. bash preprocessing/download_nyt10m.sh
2. Place both train and dev splits inside nyt10m folder.

#Run PARE
1. Download [PARE](https://github.com/dair-iitd/DSRE)
Follow README

# Exemplar generation for English 
python HYDRE/ret_give_bag_eng.py
python HYDRE/ret_single_from_bag_eng.py

# Run English HYDRE
bash infer_english.sh

# Translate-train/Translate-test data generation
we use [Codec](https://github.com/duonglm38/codec) and [EasyProject](https://github.com/edchengg/easyproject) to translate data with entity label projection.



# Exemplar generation for Indic languages
python HYDRE/ret_give_bag_indic.py $LANG
python HYDRE/ret_single_from_bag_indic.py $LANG

# Run HYDRE on Indic languages

1. English-only setting
bash infer_clingual.sh

2. Translate-train setting
bash infer_transtrain.sh   #includes exemplar paths for all ablations shown in paper (Table 5)

3. Translate-test setting
bash infer_transtest.sh


# Evaluate LLM outputs
python eval_out.py nyt10m/benchmark/${LANG}_final.jsonl $OUTPUT_FILE