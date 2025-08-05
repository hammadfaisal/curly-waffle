export TOGETHER_API_KEY=""
export OPENAI_API_KEY=""

for LANG in "ory_Orya" "sat_Olck" "mni_Mtei" "tcy_Tulu";
do
	#For API Inference

	#Choose model from below list
	#MODEL="Qwen/Qwen3-235B-A22B-Instruct-2507-tput"  #Qwen together AI
	#MODEL="google/gemma-3-4b-it" #Gemma 3 together AI
	#MODEL="gpt-4o-2024-05-13" # GPT-4o OpenAI

	EXAMPLE_PATH="nyt10m/bags_data_${LANG}_transtest/${LANG}_it2_trans_test_pare5_e5-large-v2_recall_bertbase_nonna_en_distinct_mskTrue_MAX_sent_nottune.json"
	
	#0-shot
	python scripts/infer_api.py $LANG $MODEL

	#HYDRE
	python scripts/infer_api.py $LANG $MODEL $EXAMPLE_PATH


	#For Local inference
	
	MODEL="unsloth/Meta-Llama-3.1-8B-Instruct-unsloth-bnb-4bit" #Or give path to fine-tuned Llama
	python scripts/infer_local.py $LANG $MODEL #0-shot
	python scripts/infer_local.py $LANG $MODEL $EXAMPLE_PATH #HYDRE
done



