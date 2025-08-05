export TOGETHER_API_KEY=""
export OPENAI_API_KEY=""

for LANG in "ory_Orya" "sat_Olck" "mni_Mtei" "tcy_Tulu";
do
	#For API Inference

	#Choose model from below list
	# MODEL="Qwen/Qwen3-235B-A22B-Instruct-2507-tput"  #Qwen together AI
	# MODEL="google/gemma-3-4b-it" #Gemma 3 together AI
	# MODEL="gpt-4o-2024-05-13" # GPT-4o OpenAI

	#Choose examples file from below
	#HYDRE
	#EXAMPLE_PATH="bags_data_${LANG}_transtrain/bertscore_pare5_trans_train_recall_nonna_${LANG}_distinct_mskTrue_semanticFalse_MAX_sent_nottune.json"
	
	#With sem. sim.
	#EXAMPLE_PATH="bags_data_${LANG}_transtrain/bertscore_pare5_trans_train_recall_nonna_${LANG}_distinct_mskTrue_semanticTrue_noPAREFalse_MAX_sent_nottune.json"

	#Only sem. sim.
	#EXAMPLE_PATH="bags_data_${LANG}_transtrain/bertscore_pare5_trans_train_recall_nonna_${LANG}_distinct_mskTrue_semanticTrue_noPARETrue_MAX_sent_nottune.json"
	
	#Without both (Random)
	#EXAMPLE_PATH="bags_data_${LANG}_transtrain/bge3score_${LANG}_distinct_mskTrue_semanticRandom_noPARETrue_MAX_sent_nottune.json"

	#No stage 1
 	#EXAMPLE_PATH="bags_data_${LANG}_transtrain/sent_give_${LANG}_no_bag_pare5_onlystage2.json"
	
	#0-shot
	python scripts/infer_api.py $LANG $MODEL

	#5-shot
	python scripts/infer_api.py $LANG $MODEL $EXAMPLE_PATH
	
	#No ICL exemplars (top-5 relations in prompt)
	python scripts/top5rel_no_example.py $LANG $MODEL	


	#For Local inference
	
	MODEL="unsloth/Meta-Llama-3.1-8B-Instruct-unsloth-bnb-4bit" #Or give path to fine-tuned Llama
	python scripts/infer_local.py $LANG $MODEL #0-shot
	python scripts/infer_local.py $LANG $MODEL $EXAMPLE_PATH #5-shot
done



