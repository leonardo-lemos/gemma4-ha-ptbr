# Gemma 4 E2B — Fine-Tuning para Home Assistant Assist (pt-BR)

[![Open Gemma 4 E2B In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/leonardo-lemos/gemma4-ha-ptbr/blob/main/notebooks/finetune_gemma4_e2b_ha_ptbr.ipynb) **Gemma 4 E2B**  
[![Open Nemotron-3.5-Bolt-E2B In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/leonardo-lemos/gemma4-ha-ptbr/blob/main/notebooks/finetune_nemotron_e2b_ha_ptbr.ipynb) **NVIDIA Nemotron-3.5-Bolt-E2B**  
[![Open LFM3-1.7B In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/leonardo-lemos/gemma4-ha-ptbr/blob/main/notebooks/finetune_lfm3_1_7b_ha_ptbr.ipynb) **LiquidAI LFM3-1.7B**

Pipeline completo de fine-tuning LoRA (Unsloth) do `unsloth/gemma-4-E2B-it` para controle residencial via Home Assistant Assist em português brasileiro, com exportação GGUF (`Q4_K_M` / `Q4_0` com calibração `imatrix`) para `llama-server`.

## Estrutura
- `data/train_ha_ptbr.jsonl` (2.098 exemplos validados no formato `gemma4_ha.jinja`, `--reasoning off`)
- `data/val_ha_ptbr.jsonl` (110 exemplos de validação)
- `data/imatrix_calib_ptbr.txt` (150 exemplos para calibração `llama-imatrix`)
- `data/eval_ha_ptbr_50.jsonl` (suíte fixa de 50 testes A/B)
- `notebooks/finetune_gemma4_e2b_ha_ptbr.ipynb` (treino 1-clique no Google Colab T4/L4)
- `scripts/` (`build_dataset_ptbr.py`, `eval_benchmark.py`, `deploy_s20fe.sh`)
