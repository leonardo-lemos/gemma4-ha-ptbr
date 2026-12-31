#!/usr/bin/env python3
"""
Treinamento serverless no Modal.com (GPU L4 24GB BF16) para:
  - Gemma 4 E2B (Unsloth 16-bit LoRA -> GGUF imatrix Q4_0-pure + Q4_0-hqembd + patch <eos>)
  - LFM3-1.7B-BR (PEFT 16-bit LoRA + offset mask -> GGUF imatrix Q4_0-pure + Q4_K_M)

Todos os artefatos finais (.gguf + LoRA adapters) são salvos no Modal Volume `ha-ptbr-models`.

Uso:
  # 1) Autenticar Modal (uma vez):
  modal setup
  # (ou via Doppler com MODAL_TOKEN_ID e MODAL_TOKEN_SECRET)

  # 2) Rodar os dois em paralelo na L4 (~15 min total):
  modal run scripts/modal_train.py --model both

  # 3) Ou rodar individualmente:
  modal run scripts/modal_train.py --model gemma4
  modal run scripts/modal_train.py --model lfm3

  # 4) Baixar os GGUFs prontos para ./models/:
  modal volume ls ha-ptbr-models
  modal volume get ha-ptbr-models /gemma4-e2b-ha-ptbr-v3-imatrix-Q4_0-pure.gguf ./models/
  modal volume get ha-ptbr-models /lfm3-1.7b-br-ha-ptbr-v3-imatrix-Q4_0-pure.gguf ./models/
"""

from __future__ import annotations

import os
import shutil
import struct
import subprocess
from pathlib import Path

import modal

APP_NAME = "ha-ptbr-finetune"
REPO_URL = "https://github.com/leonardo-lemos/gemma4-ha-ptbr.git"
VOLUME_NAME = "ha-ptbr-models"
HF_CACHE_VOL_NAME = "ha-ptbr-hf-cache"

app = modal.App(APP_NAME)
out_vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
hf_vol = modal.Volume.from_name(HF_CACHE_VOL_NAME, create_if_missing=True)

OUT_MOUNT = "/vol/output"
HF_CACHE_MOUNT = "/vol/hf_cache"

# Imagem leve Python 3.11 + llama.cpp CPU pré-compilado (~20s de build; PyTorch/Unsloth já trazem CUDA runtime)
base_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "cmake", "build-essential", "ninja-build", "curl")
    .run_commands(
        "git clone --depth 1 https://github.com/ggml-org/llama.cpp /opt/llama.cpp",
        "cmake -B /opt/llama.cpp/build -S /opt/llama.cpp -G Ninja "
        "-DGGML_CUDA=OFF -DLLAMA_CURL=OFF",
        "cmake --build /opt/llama.cpp/build --target llama-imatrix llama-quantize -j$(nproc)",
    )
    .pip_install("gguf", "sentencepiece", "protobuf", "huggingface_hub")
    .env(
        {
            "WANDB_DISABLED": "true",
            "TOKENIZERS_PARALLELISM": "false",
            "HF_HOME": HF_CACHE_MOUNT,
        }
    )
)

gemma4_image = base_image.pip_install("unsloth", "datasets", "trl")

lfm3_image = base_image.pip_install(
    "torch",
    "transformers",
    "accelerate",
    "peft",
    "trl",
    "datasets",
    "bitsandbytes",
)


def _run(cmd: list[str] | str, check: bool = True) -> None:
    print(f"$ {cmd if isinstance(cmd, str) else ' '.join(cmd)}", flush=True)
    subprocess.run(cmd, shell=isinstance(cmd, str), check=check)


def _clone_repo(dest: str = "/tmp/gemma4-ha-ptbr") -> str:
    shutil.rmtree(dest, ignore_errors=True)
    _run(["git", "clone", "--depth", "1", REPO_URL, dest])
    return f"{dest}/data"


def _patch_eos_control_token(path: str) -> None:
    with open(path, "r+b") as f:
        magic, ver, _, n_kv = struct.unpack("<4sIQQ", f.read(24))
        assert magic == b"GGUF" and ver == 3

        def rstr() -> str:
            return f.read(struct.unpack("<Q", f.read(8))[0]).decode("utf-8", "replace")

        tokens, ttypes_off = None, None
        sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        for _ in range(n_kv):
            k = rstr()
            vt = struct.unpack("<I", f.read(4))[0]
            if vt == 9:
                at, an = struct.unpack("<IQ", f.read(12))
                if k == "tokenizer.ggml.tokens":
                    tokens = [rstr() for _ in range(an)]
                elif k == "tokenizer.ggml.token_type":
                    ttypes_off = f.tell()
                    break
                elif at in sz:
                    f.seek(sz[at] * an, 1)
                elif at == 8:
                    for _ in range(an):
                        rstr()
            elif vt in sz:
                f.seek(sz[vt], 1)
            elif vt == 8:
                rstr()
        if tokens and tokens[1] == "<eos>" and ttypes_off is not None:
            f.seek(ttypes_off + 4)
            old = struct.unpack("<i", f.read(4))[0]
            if old != 3:
                f.seek(ttypes_off + 4)
                f.write(struct.pack("<i", 3))
                print(f"Patched <eos> em {path}: {old} -> 3", flush=True)
            else:
                print(f"<eos> já é CONTROL (3) em {path}", flush=True)


@app.function(
    image=gemma4_image,
    gpu=["L4", "A10G", "L40S"],
    timeout=7200,
    volumes={OUT_MOUNT: out_vol, HF_CACHE_MOUNT: hf_vol},
)
def train_gemma4(epochs: int = 1, tag: str = "v3") -> list[str]:
    import gc
    import unsloth  # noqa: F401 - importar antes de trl/transformers/peft
    from unsloth import FastVisionModel
    from unsloth.chat_templates import train_on_responses_only
    import torch
    from datasets import load_dataset
    from trl import SFTConfig, SFTTrainer

    print(
        f"[Gemma4] GPU: {torch.cuda.get_device_name(0)} | "
        f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB",
        flush=True,
    )
    data_dir = _clone_repo()

    model_name = "unsloth/gemma-4-E2B-it"
    model, processor = FastVisionModel.from_pretrained(
        model_name,
        load_in_4bit=False,
        use_gradient_checkpointing="unsloth",
    )
    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=16,
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        random_state=42,
    )
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor

    train_ds = load_dataset("json", data_files=f"{data_dir}/train_ha_ptbr.jsonl", split="train")
    val_ds = load_dataset("json", data_files=f"{data_dir}/val_ha_ptbr.jsonl", split="train")
    print(f"[Gemma4] Train: {len(train_ds)} | Val: {len(val_ds)} | Epochs: {epochs}", flush=True)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        args=SFTConfig(
            dataset_text_field="text",
            max_length=3072,
            per_device_train_batch_size=2,
            per_device_eval_batch_size=2,
            gradient_accumulation_steps=8,
            warmup_ratio=0.05,
            num_train_epochs=epochs,
            learning_rate=1.5e-4,
            lr_scheduler_type="cosine",
            optim="adamw_8bit",
            weight_decay=0.01,
            logging_steps=10,
            eval_strategy="steps",
            eval_steps=40,
            save_strategy="steps",
            save_steps=40,
            save_total_limit=2,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            fp16=not torch.cuda.is_bf16_supported(),
            bf16=torch.cuda.is_bf16_supported(),
            seed=42,
            output_dir="/tmp/checkpoints_gemma4",
            report_to="none",
        ),
    )
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|turn>user\n",
        response_part="<|turn>model\n",
    )

    stats = trainer.train()
    print("[Gemma4] Treino concluído:", stats, flush=True)

    # Backup do LoRA adapter no Volume
    lora_dir = f"{OUT_MOUNT}/gemma4-e2b-ha-ptbr-{tag}-lora"
    model.save_pretrained(lora_dir)
    tokenizer.save_pretrained(lora_dir)

    # Sanidade rápida
    FastVisionModel.for_inference(model)
    sample_prompt = val_ds[0]["text"].split("<|turn>model\n")[0] + "<|turn>model\n"
    inputs = tokenizer(sample_prompt, return_tensors="pt").to("cuda")
    out = model.generate(**inputs, max_new_tokens=120, temperature=0.2, top_p=0.9, do_sample=True)
    print("[Gemma4] Amostra:", tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=False), flush=True)

    merged_dir = "/tmp/gemma4-e2b-ha-ptbr-merged"
    model.save_pretrained_merged(merged_dir, tokenizer, save_method="merged_16bit")
    shutil.rmtree("/tmp/checkpoints_gemma4", ignore_errors=True)
    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()

    f16_path = "/tmp/gemma4-e2b-ha-ptbr-f16.gguf"
    imatrix_path = "/tmp/imatrix_gemma4.dat"
    _run(["python3", "/opt/llama.cpp/convert_hf_to_gguf.py", merged_dir, "--outfile", f16_path, "--outtype", "f16"])
    shutil.rmtree(merged_dir, ignore_errors=True)

    _run(
        [
            "/opt/llama.cpp/build/bin/llama-imatrix",
            "-m", f16_path,
            "-f", f"{data_dir}/imatrix_calib_ptbr.txt",
            "-o", imatrix_path,
            "-t", str(os.cpu_count() or 4),
            "--chunks", "60",
        ]
    )

    out_pure = f"{OUT_MOUNT}/gemma4-e2b-ha-ptbr-{tag}-imatrix-Q4_0-pure.gguf"
    out_hq = f"{OUT_MOUNT}/gemma4-e2b-ha-ptbr-{tag}-imatrix-Q4_0-hqembd.gguf"

    _run(["/opt/llama.cpp/build/bin/llama-quantize", "--pure", "--imatrix", imatrix_path, f16_path, out_pure, "Q4_0"])
    _run(
        [
            "/opt/llama.cpp/build/bin/llama-quantize",
            "--pure",
            "--token-embedding-type", "q6_k",
            "--imatrix", imatrix_path,
            f16_path,
            out_hq,
            "Q4_0",
        ]
    )
    os.remove(f16_path)

    for gguf_path in (out_pure, out_hq):
        _patch_eos_control_token(gguf_path)

    out_vol.commit()
    hf_vol.commit()
    return [Path(out_pure).name, Path(out_hq).name]


@app.function(
    image=lfm3_image,
    gpu=["L40S", "A10G", "L4"],
    cpu=16.0,
    memory=32768,
    timeout=14400,
    volumes={OUT_MOUNT: out_vol, HF_CACHE_MOUNT: hf_vol},
)
def train_lfm3(epochs: int = 2, tag: str = "v4", chunks: int = 24) -> list[str]:
    import gc
    import torch
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq, Trainer, TrainingArguments

    print(
        f"[LFM3] GPU: {torch.cuda.get_device_name(0)} | "
        f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB",
        flush=True,
    )
    data_dir = _clone_repo()

    model_name = "fabriciocarraro/LFM3-1.7B-BR"
    max_len = 3584
    has_bf16 = torch.cuda.get_device_capability(0)[0] >= 8
    dtype = torch.bfloat16 if has_bf16 else torch.float16

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.model_max_length = max_len

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        torch_dtype=dtype,
        device_map="auto",
        use_kernels=False,
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()

    lora_cfg = LoraConfig(
        r=32,
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        use_rslora=False,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "w1", "w2", "w3", "in_proj", "out_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    train_raw = load_dataset("json", data_files=f"{data_dir}/lfm3_train_ha_ptbr.jsonl", split="train")
    val_raw = load_dataset("json", data_files=f"{data_dir}/lfm3_val_ha_ptbr.jsonl", split="train")
    print(f"[LFM3] Train: {len(train_raw)} | Val: {len(val_raw)} | Epochs: {epochs}", flush=True)

    ast_hdr = "<|im_start|>assistant\n"
    think_hdr = "<think></think>"
    end_tag = "<|im_end|>"

    def tokenize_and_mask(example: dict) -> dict:
        text = example["text"]
        enc = tokenizer(
            text,
            truncation=True,
            max_length=max_len,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        spans = []
        pos = 0
        while True:
            s = text.find(ast_hdr, pos)
            if s == -1:
                break
            start_char = s + len(ast_hdr)
            if text.startswith(think_hdr, start_char):
                start_char += len(think_hdr)
            e = text.find(end_tag, start_char)
            end_char = (e + len(end_tag)) if e != -1 else len(text)
            spans.append((start_char, end_char))
            pos = end_char

        labels = []
        for tid, (cs, ce) in zip(enc["input_ids"], enc["offset_mapping"]):
            in_resp = any(cs >= a and ce <= b and ce > cs for a, b in spans)
            labels.append(tid if in_resp else -100)
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "labels": labels,
        }

    train_ds = train_raw.map(tokenize_and_mask, remove_columns=train_raw.column_names)
    val_ds = val_raw.map(tokenize_and_mask, remove_columns=val_raw.column_names)

    trainer = Trainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, pad_to_multiple_of=8, label_pad_token_id=-100),
        args=TrainingArguments(
            per_device_train_batch_size=2,
            per_device_eval_batch_size=2,
            gradient_accumulation_steps=8,
            warmup_steps=15,
            num_train_epochs=epochs,
            learning_rate=1e-4,
            max_grad_norm=0.5,
            lr_scheduler_type="cosine",
            optim="adamw_8bit",
            weight_decay=0.01,
            logging_steps=10,
            eval_strategy="steps",
            eval_steps=40,
            save_strategy="steps",
            save_steps=40,
            save_total_limit=2,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            fp16=not has_bf16,
            bf16=has_bf16,
            seed=42,
            output_dir="/tmp/checkpoints_lfm3",
            report_to="none",
        ),
    )

    stats = trainer.train()
    print("[LFM3] SFT concluído:", stats, flush=True)

    # Backup do LoRA pós-SFT no Volume antes do DPO
    sft_lora_dir = f"{OUT_MOUNT}/lfm3-1.7b-br-ha-ptbr-{tag}-sft-lora"
    model.save_pretrained(sft_lora_dir)
    tokenizer.save_pretrained(sft_lora_dir)
    out_vol.commit()
    hf_vol.commit()

    # Fase 2: On-Policy DPO pós-SFT (se data/lfm3_dpo_pairs.jsonl existir)
    dpo_path = Path(data_dir) / "lfm3_dpo_pairs.jsonl"
    if dpo_path.exists():
        try:
            from trl import DPOConfig, DPOTrainer

            del trainer
            gc.collect()
            torch.cuda.empty_cache()

            dpo_ds = load_dataset("json", data_files=str(dpo_path), split="train")
            print(f"[LFM3] Iniciando On-Policy DPO com {len(dpo_ds)} pares...", flush=True)
            dpo_args = DPOConfig(
                beta=0.1,
                max_length=max_len,
                learning_rate=1e-5,
                per_device_train_batch_size=1,
                gradient_accumulation_steps=8,
                num_train_epochs=1,
                warmup_ratio=0.1,
                lr_scheduler_type="cosine",
                optim="adamw_8bit",
                max_grad_norm=0.5,
                bf16=has_bf16,
                fp16=not has_bf16,
                logging_steps=5,
                save_strategy="no",
                output_dir="/tmp/dpo_lfm3",
                report_to="none",
                remove_unused_columns=False,
            )
            dpo_trainer = DPOTrainer(
                model=model,
                ref_model=None,
                args=dpo_args,
                train_dataset=dpo_ds,
                processing_class=tokenizer,
            )
            dpo_stats = dpo_trainer.train()
            print("[LFM3] On-Policy DPO concluído:", dpo_stats, flush=True)
            del dpo_trainer
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as e:
            import traceback
            print(f"[LFM3] AVISO: DPO falhou ({e}), mantendo modelo SFT:", flush=True)
            traceback.print_exc()

    # Backup do LoRA final (pós-DPO) no Volume
    lora_dir = f"{OUT_MOUNT}/lfm3-1.7b-br-ha-ptbr-{tag}-lora"
    model.save_pretrained(lora_dir)
    tokenizer.save_pretrained(lora_dir)
    out_vol.commit()

    # Sanidade rápida
    model.config.use_cache = True
    model.eval()
    sample_prompt = val_raw[0]["text"].split("<|im_start|>assistant\n<think></think>")[0] + "<|im_start|>assistant\n<think></think>"
    inputs = tokenizer(sample_prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=120, temperature=0.1, top_p=0.9, do_sample=True)
    print("[LFM3] Amostra:", tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=False), flush=True)

    merged_dir = "/tmp/lfm3-1.7b-ha-ptbr-merged"
    merged = model.merge_and_unload()
    merged.save_pretrained(merged_dir, safe_serialization=True)
    tokenizer.save_pretrained(merged_dir)

    shutil.rmtree("/tmp/checkpoints_lfm3", ignore_errors=True)
    shutil.rmtree("/tmp/dpo_lfm3", ignore_errors=True)
    del model, merged
    gc.collect()
    torch.cuda.empty_cache()

    f16_path = "/tmp/lfm3-1.7b-ha-ptbr-f16.gguf"
    imatrix_path = "/tmp/imatrix_lfm3.gguf"
    _run(["python3", "/opt/llama.cpp/convert_hf_to_gguf.py", merged_dir, "--outfile", f16_path, "--outtype", "f16"])
    shutil.rmtree(merged_dir, ignore_errors=True)

    _run(
        [
            "/opt/llama.cpp/build/bin/llama-imatrix",
            "-m", f16_path,
            "-f", f"{data_dir}/lfm3_imatrix_calib_ptbr.txt",
            "-o", imatrix_path,
            "-t", "16",
            "--chunks", str(chunks),
        ]
    )

    out_q8 = f"{OUT_MOUNT}/lfm3-1.7b-br-ha-ptbr-{tag}-imatrix-Q4_0-q8embd.gguf"
    out_q8attn = f"{OUT_MOUNT}/lfm3-1.7b-br-ha-ptbr-{tag}-imatrix-Q4_0-q8attn.gguf"
    out_pure = f"{OUT_MOUNT}/lfm3-1.7b-br-ha-ptbr-{tag}-imatrix-Q4_0-pure.gguf"

    _run(["/opt/llama.cpp/build/bin/llama-quantize", "--pure", "--imatrix", imatrix_path, f16_path, out_pure, "Q4_0"])
    _run(["/opt/llama.cpp/build/bin/llama-quantize", "--pure", "--token-embedding-type", "q8_0", "--imatrix", imatrix_path, f16_path, out_q8, "Q4_0"])
    results = [Path(out_pure).name, Path(out_q8).name]
    try:
        _run([
            "/opt/llama.cpp/build/bin/llama-quantize",
            "--pure",
            "--token-embedding-type", "q8_0",
            "--tensor-type", "attn_.*=q8_0",
            "--imatrix", imatrix_path,
            f16_path,
            out_q8attn,
            "Q4_0",
        ])
        results.append(Path(out_q8attn).name)
    except Exception as e:
        print(f"[LFM3] AVISO: quantização --tensor-type attn_.*=q8_0 falhou: {e}", flush=True)
    os.remove(f16_path)

    out_vol.commit()
    return results


@app.function(
    image=gemma4_image,
    gpu=["L4", "A10G", "L40S"],
    cpu=16.0,
    memory=32768,
    timeout=7200,
    volumes={OUT_MOUNT: out_vol, HF_CACHE_MOUNT: hf_vol},
)
def export_gemma4(tag: str = "v3", chunks: int = 24) -> list[str]:
    import unsloth  # noqa: F401 - must be imported before trl/transformers/peft
    import gc
    import torch
    from unsloth import FastVisionModel

    out_vol.reload()
    data_dir = _clone_repo()
    lora_dir = f"{OUT_MOUNT}/gemma4-e2b-ha-ptbr-{tag}-lora"
    if not Path(lora_dir).exists():
        raise FileNotFoundError(f"LoRA não encontrado em {lora_dir}")

    print(f"[Export Gemma4] Carregando LoRA de {lora_dir}...", flush=True)
    model, processor = FastVisionModel.from_pretrained(
        model_name=lora_dir,
        max_seq_length=3072,
        load_in_4bit=True,
    )
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor

    merged_dir = "/tmp/gemma4-e2b-ha-ptbr-merged"
    model.save_pretrained_merged(merged_dir, tokenizer, save_method="merged_16bit")
    del model, processor
    gc.collect()
    torch.cuda.empty_cache()

    f16_path = "/tmp/gemma4-e2b-ha-ptbr-f16.gguf"
    imatrix_path = "/tmp/imatrix_gemma4.gguf"
    _run(["python3", "/opt/llama.cpp/convert_hf_to_gguf.py", merged_dir, "--outfile", f16_path, "--outtype", "f16"])
    shutil.rmtree(merged_dir, ignore_errors=True)

    _run(
        [
            "/opt/llama.cpp/build/bin/llama-imatrix",
            "-m", f16_path,
            "-f", f"{data_dir}/imatrix_calib_ptbr.txt",
            "-o", imatrix_path,
            "-t", "16",
            "--chunks", str(chunks),
        ]
    )

    out_pure = f"{OUT_MOUNT}/gemma4-e2b-ha-ptbr-{tag}-imatrix-Q4_0-pure.gguf"
    out_hq = f"{OUT_MOUNT}/gemma4-e2b-ha-ptbr-{tag}-imatrix-Q4_0-hqembd.gguf"

    _run(["/opt/llama.cpp/build/bin/llama-quantize", "--pure", "--imatrix", imatrix_path, f16_path, out_pure, "Q4_0"])
    _run(
        [
            "/opt/llama.cpp/build/bin/llama-quantize",
            "--pure",
            "--token-embedding-type", "q6_k",
            "--imatrix", imatrix_path,
            f16_path,
            out_hq,
            "Q4_0",
        ]
    )
    os.remove(f16_path)

    for gguf_path in (out_pure, out_hq):
        _patch_eos_control_token(gguf_path)

    out_vol.commit()
    return [Path(out_pure).name, Path(out_hq).name]


@app.function(
    image=lfm3_image,
    cpu=16.0,
    memory=32768,
    timeout=7200,
    volumes={OUT_MOUNT: out_vol, HF_CACHE_MOUNT: hf_vol},
)
def export_lfm3(tag: str = "v3", chunks: int = 24) -> list[str]:
    import gc
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_vol.reload()
    data_dir = _clone_repo()
    lora_dir = f"{OUT_MOUNT}/lfm3-1.7b-br-ha-ptbr-{tag}-lora"
    if not Path(lora_dir).exists():
        raise FileNotFoundError(f"LoRA não encontrado em {lora_dir}")

    model_name = "fabriciocarraro/LFM3-1.7B-BR"
    print(f"[Export LFM3] Carregando base {model_name} + LoRA {lora_dir}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(lora_dir, trust_remote_code=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        use_kernels=False,
    )
    model = PeftModel.from_pretrained(base_model, lora_dir)
    merged = model.merge_and_unload()

    merged_dir = "/tmp/lfm3-1.7b-ha-ptbr-merged"
    merged.save_pretrained(merged_dir, safe_serialization=True)
    tokenizer.save_pretrained(merged_dir)
    del model, base_model, merged
    gc.collect()

    f16_path = "/tmp/lfm3-1.7b-ha-ptbr-f16.gguf"
    imatrix_path = "/tmp/imatrix_lfm3.gguf"
    _run(["python3", "/opt/llama.cpp/convert_hf_to_gguf.py", merged_dir, "--outfile", f16_path, "--outtype", "f16"])
    shutil.rmtree(merged_dir, ignore_errors=True)

    _run(
        [
            "/opt/llama.cpp/build/bin/llama-imatrix",
            "-m", f16_path,
            "-f", f"{data_dir}/lfm3_imatrix_calib_ptbr.txt",
            "-o", imatrix_path,
            "-t", "16",
            "--chunks", str(chunks),
        ]
    )

    out_pure = f"{OUT_MOUNT}/lfm3-1.7b-br-ha-ptbr-{tag}-imatrix-Q4_0-pure.gguf"
    out_hq = f"{OUT_MOUNT}/lfm3-1.7b-br-ha-ptbr-{tag}-imatrix-Q4_0-hqembd.gguf"

    _run(["/opt/llama.cpp/build/bin/llama-quantize", "--pure", "--imatrix", imatrix_path, f16_path, out_pure, "Q4_0"])
    _run(
        [
            "/opt/llama.cpp/build/bin/llama-quantize",
            "--pure",
            "--token-embedding-type", "q6_k",
            "--imatrix", imatrix_path,
            f16_path,
            out_hq,
            "Q4_0",
        ]
    )
    os.remove(f16_path)

    out_vol.commit()
    return [Path(out_pure).name, Path(out_hq).name]


@app.function(
    image=gemma4_image,
    gpu=["L4", "A10G", "L40S"],
    cpu=16.0,
    memory=32768,
    timeout=7200,
    volumes={OUT_MOUNT: out_vol, HF_CACHE_MOUNT: hf_vol},
)
def train_nemotron(epochs: int = 1, tag: str = "v3", chunks: int = 24) -> list[str]:
    import unsloth  # noqa: F401 - must be imported before trl/transformers/peft
    import gc
    import torch
    from datasets import load_dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastVisionModel
    from unsloth.chat_templates import train_on_responses_only

    print(
        f"[Nemotron] GPU: {torch.cuda.get_device_name(0)} | "
        f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB",
        flush=True,
    )
    data_dir = _clone_repo()

    model_name = "nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16"
    model, processor = FastVisionModel.from_pretrained(
        model_name,
        max_seq_length=3072,
        load_in_4bit=True,
        use_gradient_checkpointing="unsloth",
    )
    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=16,
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        random_state=42,
    )
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor

    train_ds = load_dataset("json", data_files=f"{data_dir}/train_ha_ptbr.jsonl", split="train")
    val_ds = load_dataset("json", data_files=f"{data_dir}/val_ha_ptbr.jsonl", split="train")
    print(f"[Nemotron] Train: {len(train_ds)} | Val: {len(val_ds)} | Epochs: {epochs}", flush=True)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        args=SFTConfig(
            dataset_text_field="text",
            max_length=3072,
            per_device_train_batch_size=2,
            per_device_eval_batch_size=2,
            gradient_accumulation_steps=8,
            warmup_ratio=0.05,
            num_train_epochs=epochs,
            learning_rate=1.5e-4,
            lr_scheduler_type="cosine",
            optim="adamw_8bit",
            weight_decay=0.01,
            logging_steps=10,
            eval_strategy="steps",
            eval_steps=40,
            save_strategy="steps",
            save_steps=40,
            save_total_limit=2,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            fp16=not torch.cuda.is_bf16_supported(),
            bf16=torch.cuda.is_bf16_supported(),
            seed=42,
            output_dir="/tmp/checkpoints_nemotron",
            report_to="none",
        ),
    )
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|turn>user\n",
        response_part="<|turn>model\n",
    )

    stats = trainer.train()
    print("[Nemotron] Treino concluído:", stats, flush=True)

    lora_dir = f"{OUT_MOUNT}/nemotron35-bolt-e2b-ha-ptbr-{tag}-lora"
    model.save_pretrained(lora_dir)
    tokenizer.save_pretrained(lora_dir)
    out_vol.commit()
    hf_vol.commit()

    FastVisionModel.for_inference(model)
    sample_prompt = val_ds[0]["text"].split("<|turn>model\n")[0] + "<|turn>model\n"
    inputs = tokenizer(sample_prompt, return_tensors="pt").to("cuda")
    out = model.generate(**inputs, max_new_tokens=120, temperature=0.2, top_p=0.9, do_sample=True)
    print("[Nemotron] Amostra:", tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=False), flush=True)

    merged_dir = "/tmp/nemotron35-bolt-e2b-ha-ptbr-merged"
    model.save_pretrained_merged(merged_dir, tokenizer, save_method="merged_16bit")
    shutil.rmtree("/tmp/checkpoints_nemotron", ignore_errors=True)
    del trainer, model, processor
    gc.collect()
    torch.cuda.empty_cache()

    f16_path = "/tmp/nemotron35-bolt-e2b-ha-ptbr-f16.gguf"
    imatrix_path = "/tmp/imatrix_nemotron.gguf"
    _run(["python3", "/opt/llama.cpp/convert_hf_to_gguf.py", merged_dir, "--outfile", f16_path, "--outtype", "f16"])
    shutil.rmtree(merged_dir, ignore_errors=True)

    _run(
        [
            "/opt/llama.cpp/build/bin/llama-imatrix",
            "-m", f16_path,
            "-f", f"{data_dir}/imatrix_calib_ptbr.txt",
            "-o", imatrix_path,
            "-t", "16",
            "--chunks", str(chunks),
        ]
    )

    out_pure = f"{OUT_MOUNT}/nemotron35-bolt-e2b-ha-ptbr-{tag}-imatrix-Q4_0-pure.gguf"
    out_hq = f"{OUT_MOUNT}/nemotron35-bolt-e2b-ha-ptbr-{tag}-imatrix-Q4_0-hqembd.gguf"

    _run(["/opt/llama.cpp/build/bin/llama-quantize", "--pure", "--imatrix", imatrix_path, f16_path, out_pure, "Q4_0"])
    _run(
        [
            "/opt/llama.cpp/build/bin/llama-quantize",
            "--pure",
            "--token-embedding-type", "q6_k",
            "--imatrix", imatrix_path,
            f16_path,
            out_hq,
            "Q4_0",
        ]
    )
    os.remove(f16_path)

    for gguf_path in (out_pure, out_hq):
        _patch_eos_control_token(gguf_path)

    out_vol.commit()
    return [Path(out_pure).name, Path(out_hq).name]


@app.local_entrypoint()
def main(model: str = "both", epochs: int = 1, tag: str = "v3") -> None:
    model = model.lower().strip()
    if model == "both":
        print(f"Disparando Gemma 4 E2B e LFM3-1.7B-BR em paralelo no Modal (L4, epochs={epochs}, tag={tag})...", flush=True)
        h_gemma = train_gemma4.spawn(epochs=epochs, tag=tag)
        h_lfm3 = train_lfm3.spawn(epochs=epochs, tag=tag)
        res_gemma = h_gemma.get()
        res_lfm3 = h_lfm3.get()
        print("Concluído! Arquivos no Volume ha-ptbr-models:", res_gemma + res_lfm3, flush=True)
    elif model == "gemma4":
        res = train_gemma4.remote(epochs=epochs, tag=tag)
        print("Concluído! Arquivos no Volume ha-ptbr-models:", res, flush=True)
    elif model == "lfm3":
        res = train_lfm3.remote(epochs=epochs, tag=tag)
        print("Concluído! Arquivos no Volume ha-ptbr-models:", res, flush=True)
    elif model == "nemotron":
        res = train_nemotron.remote(epochs=epochs, tag=tag)
        print("Concluído! Arquivos no Volume ha-ptbr-models:", res, flush=True)
    elif model == "nemotron-lfm3":
        print("Disparando Nemotron-3.5-Bolt-E2B v4 (1 ep) e LFM3-1.7B-BR v5 (2 ep) em paralelo no Modal...", flush=True)
        h_nem = train_nemotron.spawn(epochs=1, tag="v4")
        h_lfm = train_lfm3.spawn(epochs=2, tag="v5")
        res_nem = h_nem.get()
        res_lfm = h_lfm.get()
        print("Concluído! Arquivos no Volume ha-ptbr-models:", res_nem + res_lfm, flush=True)
    elif model == "export-gemma4":
        res = export_gemma4.remote(tag=tag)
        print("Export Gemma 4 concluído! Arquivos no Volume ha-ptbr-models:", res, flush=True)
    elif model == "export-lfm3":
        res = export_lfm3.remote(tag=tag)
        print("Export LFM3 concluído! Arquivos no Volume ha-ptbr-models:", res, flush=True)
    else:
        raise ValueError("Use --model both | gemma4 | lfm3 | nemotron | export-gemma4 | export-lfm3")
