#!/usr/bin/env python3
"""
Constrói o dataset de fine-tuning em pt-BR para LiquidAI/LFM3-1.7B + Home Assistant Assist.
- Reutiliza os geradores validados de build_dataset_ptbr.py (casa real, casas virtuais,
  comandos compostos, clima/mar, delegação cloud Gemini, recusas negativas, TTS limpo)
- Renderiza no template oficial templates/lfm3_ha.jinja com enable_thinking=False
- Garante zero vazamento tanto da suíte eval_ha_ptbr_50.jsonl quanto da eval_ha_ptbr_v2_100.jsonl
- Gera data/lfm3_train_ha_ptbr.jsonl, data/lfm3_val_ha_ptbr.jsonl e data/lfm3_imatrix_calib_ptbr.txt
"""

import argparse
import json
import random
import re
from pathlib import Path
from jinja2 import Environment

import build_dataset_ptbr as b

BASE_DIR = Path(__file__).resolve().parent.parent
TEMPLATE_PATH = BASE_DIR / "templates" / "lfm3_ha.jinja"
EVAL_V2_PATH = BASE_DIR / "data" / "eval_ha_ptbr_v2_100.jsonl"


def load_eval_user_prompts() -> set[str]:
    prompts = set()
    for path in (b.EVAL_PATH, EVAL_V2_PATH):
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("user"):
                prompts.add(row["user"].strip().lower())
            for m in row.get("messages") or []:
                if m.get("role") == "user" and m.get("content"):
                    prompts.add(m["content"].strip().lower())
    return prompts


def validate_lfm3_example(ex: dict, rendered: str, eval_users: set[str]) -> tuple[bool, str]:
    msgs = ex["messages"]
    user_txt = next(m["content"] for m in msgs if m["role"] == "user").strip().lower()
    if user_txt in eval_users:
        return False, "eval_leakage"

    for m in msgs:
        if m["role"] == "assistant":
            if m.get("content") and not b.is_tts_clean(m["content"]):
                return False, f"tts_dirty:{m['content']}"
            for tc in m.get("tool_calls") or []:
                fn = tc["function"]
                if fn["name"] in ("HassTurnOn", "HassTurnOff"):
                    args = fn.get("arguments") or {}
                    doms = args.get("domain") or []
                    if ("light" in doms or "switch" in doms) and "device_class" in args:
                        return False, "device_class_on_light_or_switch"

    if "<|im_start|>assistant\n<think></think>" not in rendered:
        return False, "missing_empty_think_header"
    if not rendered.endswith("<|im_end|>\n"):
        return False, "template_boundary_invalid"
    return True, "ok"


def main():
    parser = argparse.ArgumentParser(description="Build LFM3-1.7B HA PT-BR dataset")
    parser.add_argument("--distilled-path", type=Path, default=b.DISTILLED_PATH)
    parser.add_argument("--no-distilled", action="store_true", help="Ignora data/distilled_ha_ptbr.jsonl")
    args = parser.parse_args()

    rng = random.Random(42)
    banks = json.loads(b.BANKS_PATH.read_text(encoding="utf-8"))
    tools = json.loads(b.TOOLS_PATH.read_text(encoding="utf-8"))
    eval_users = load_eval_user_prompts()

    raw_tmpl = TEMPLATE_PATH.read_text(encoding="utf-8")
    # Remove extensões HuggingFace {% generation %}/{% endgeneration %} para renderização pura em Jinja2
    clean_tmpl = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", raw_tmpl)

    env = Environment(trim_blocks=False, lstrip_blocks=False)
    env.filters["tojson"] = lambda v: json.dumps(v, ensure_ascii=False)
    template = env.from_string(clean_tmpl)

    raw_examples = []
    for i in range(1250):
        ex = b.generate_device_example(rng, banks, include_real=(i < 250))
        if ex:
            raw_examples.append(ex)

    for i in range(220):
        ex = b.generate_compound_example(rng, banks, include_real=(i < 45))
        if ex:
            raw_examples.append(ex)

    for _ in range(120):
        raw_examples.append(b.generate_weather_sea_example(rng, banks))
    for _ in range(240):
        raw_examples.append(b.generate_weather_sea_tool_example(rng, banks))

    for _ in range(100):
        raw_examples.append(b.generate_datetime_example(rng, banks))

    for _ in range(260):
        raw_examples.append(b.generate_negative_example(rng, banks))

    for _ in range(120):
        raw_examples.append(b.generate_cloud_delegation_example(rng, banks))

    qa_pool = banks["general_qa_ptbr"]
    for i in range(180):
        raw_examples.append(b.generate_qa_example(rng, banks, qa_pool[i % len(qa_pool)]))

    # Exemplos destilados via NanoGPT (formato neutro, quando disponíveis)
    distilled_loaded = [] if args.no_distilled else b.load_distilled_examples(args.distilled_path)
    raw_examples.extend(distilled_loaded)

    validated = []
    rejected = {}
    seen_hashes = set()
    source_counts = {"programmatic": 0, "distilled": 0}

    for ex in raw_examples:
        rendered = template.render(
            messages=ex["messages"],
            tools=tools,
            bos_token="<|startoftext|>",
            enable_thinking=False,
            preserve_thinking=False,
            add_generation_prompt=False,
        )
        ok, reason = validate_lfm3_example(ex, rendered, eval_users)
        if not ok:
            rejected[reason] = rejected.get(reason, 0) + 1
            continue
        key = hash(rendered)
        if key in seen_hashes:
            continue
        seen_hashes.add(key)
        src = ex.get("source", "programmatic")
        source_counts[src] = source_counts.get(src, 0) + 1
        validated.append({"category": ex["category"], "text": rendered})

    rng.shuffle(validated)
    val_size = max(100, int(len(validated) * 0.05))
    val_set = validated[:val_size]
    train_set = validated[val_size:]

    train_path = BASE_DIR / "data" / "lfm3_train_ha_ptbr.jsonl"
    val_path = BASE_DIR / "data" / "lfm3_val_ha_ptbr.jsonl"
    imatrix_path = BASE_DIR / "data" / "lfm3_imatrix_calib_ptbr.txt"

    with train_path.open("w", encoding="utf-8") as f:
        for row in train_set:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with val_path.open("w", encoding="utf-8") as f:
        for row in val_set:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with imatrix_path.open("w", encoding="utf-8") as f:
        for row in train_set[:150]:
            f.write(row["text"] + "\n")

    cat_counts = {}
    for row in validated:
        cat_counts[row["category"]] = cat_counts.get(row["category"], 0) + 1

    print(f"Total validated unique LFM3 examples: {len(validated)} (programmatic={source_counts['programmatic']}, distilled={source_counts['distilled']})")
    print(f"  Train: {len(train_set)} -> {train_path}")
    print(f"  Val:   {len(val_set)} -> {val_path}")
    print(f"  Imatrix calib: 150 -> {imatrix_path}")
    print(f"  By category: {json.dumps(cat_counts, ensure_ascii=False)}")
    if rejected:
        print(f"  Rejected: {json.dumps(rejected, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
