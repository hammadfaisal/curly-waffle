LANG=$1  #choose from these: (1) ory_Orya, (2) sat_Olck, (3) mni_Mtei, (4) tcy_Tulu
python scripts/finetune_llama.py --config configs/config_sft_${LANG}.yaml
