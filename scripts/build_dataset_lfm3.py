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
EVAL_V3_PATH = BASE_DIR / "data" / "eval_ha_ptbr_v3_hard_100.jsonl"

PT_TO_EN_COLOR = {
    "roxo": "purple", "roxa": "purple", "lilás": "purple", "lilas": "purple", "violeta": "purple",
    "rosa": "pink", "cor-de-rosa": "pink",
    "azul": "blue",
    "verde": "green",
    "vermelho": "red", "vermelha": "red",
    "amarelo": "yellow", "amarela": "yellow",
    "laranja": "orange", "alaranjado": "orange",
    "branco": "white", "branca": "white",
    "ciano": "cyan", "turquesa": "turquoise", "magenta": "magenta",
}


def sanitize_example_args(ex: dict) -> dict:
    """Normaliza cores PT-BR -> EN e impede envio simultâneo de color + temperature."""
    for m in ex.get("messages", []):
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            if fn.get("name") == "HassLightSet":
                args = fn.get("arguments")
                if isinstance(args, dict):
                    if "color" in args and isinstance(args["color"], str):
                        c_low = args["color"].strip().lower()
                        if c_low in PT_TO_EN_COLOR:
                            args["color"] = PT_TO_EN_COLOR[c_low]
                    if "color" in args and "temperature" in args:
                        del args["temperature"]
    return ex


def generate_v4_targeted_examples(rng: random.Random, banks: dict) -> list[dict]:
    """Exemplos cirúrgicos para corrigir fraquezas do LFM3 v3 (cores EN, HassSetPosition, follow-up AC)."""
    out = []
    color_pairs = [
        ("roxo", "purple"), ("roxa", "purple"), ("rosa", "pink"),
        ("verde", "green"), ("amarelo", "yellow"), ("amarela", "yellow"),
        ("laranja", "orange"), ("azul", "blue"), ("vermelho", "red"), ("vermelha", "red"),
    ]
    light_targets = [
        ("Luz do quarto", "Quarto", ["a luz do quarto", "a lâmpada do quarto", "a lus do quarto", "a lampada do quarto"]),
        ("Fita LED da cozinha", "Cozinha", ["a fita LED da cozinha", "a fita led da cosinha"]),
        ("Abajur da sala", "Sala", ["o abajur da sala", "a luz da sala"]),
        ("Luz do escritório", "Escritório", ["a luz do escritório", "a lampada do escritorio"]),
    ]
    # 1) ~80 exemplos de HassLightSet (cor PT->EN + brilho + STT, sem temperature)
    for idx in range(80):
        use_real = idx < 45
        if use_real:
            name, area, aliases = light_targets[0]
            devices = b.build_virtual_home(rng, banks, include_real_home=True)
            sys_prompt = b.make_system_prompt(rng, banks, devices)
        else:
            name, area, aliases = rng.choice(light_targets[1:])
            devices = b.build_virtual_home(rng, banks, include_real_home=False)
            sys_prompt = b.make_system_prompt(rng, banks, devices)
            if name not in sys_prompt:
                sys_prompt += f"\n- names: {name}\n  domain: light\n  areas: {area}\n  state: 'on'"
        pt_col, en_col = rng.choice(color_pairs)
        alias = rng.choice(aliases)
        br = rng.choice([15, 20, 25, 30, 40, 45, 50, 60, 65, 70, 75, 80, 90])
        templates = [
            f"bota {alias} no {pt_col} com {br} por cento",
            f"coloca {alias} {pt_col} brilho {br} por cento",
            f"muda {alias} pra {pt_col} em {br}%",
            f"deixa {alias} na cor {pt_col} com {br} por cento de brilho",
            f"poe {alias} {pt_col} {br} por cento",
            f"deixa {alias} {pt_col}",
        ]
        t = rng.choice(templates)
        args = {"name": name, "area": area, "color": en_col}
        if str(br) in t:
            args["brightness"] = br
        out.append({
            "category": "v4_light_color_stt",
            "source": "programmatic",
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": t},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "HassLightSet", "arguments": args}}]},
            ],
        })

    # 2) ~50 exemplos de HassSetPosition (persianas/cortinas/blackouts, simples e composto)
    cover_targets = [
        ("Persiana da sala", "Sala", "persiana da sala"),
        ("Blackout do quarto", "Quarto", "blackout do quarto"),
        ("Cortina da suíte", "Suíte", "cortina da suíte"),
        ("Persiana do escritório", "Escritório", "persiana do escritório"),
    ]
    for idx in range(50):
        name, area, phrase = rng.choice(cover_targets)
        devices = b.build_virtual_home(rng, banks, include_real_home=False)
        sys_prompt = b.make_system_prompt(rng, banks, devices)
        sys_prompt += f"\n- names: {name}\n  domain: cover\n  areas: {area}\n  state: 'closed'"
        pos, phrase_pos = rng.choice([
            (100, f"abre a {phrase} toda"),
            (100, f"abre o {phrase} totalmente"),
            (50, f"abre a {phrase} pela metade"),
            (50, f"deixa o {phrase} em 50 por cento"),
            (75, f"abre o {phrase} em 75 por cento"),
            (30, f"coloca a {phrase} em 30 por cento"),
            (0, f"fecha a {phrase} toda"),
        ])
        if idx % 2 == 0:
            # Composto: persiana + desligar ventilador ou abajur
            sys_prompt += "\n- fan.escritorio: Ventilador do escritório (área: Escritório, estado: on)"
            user_txt = f"{phrase_pos} e desliga o ventilador do escritório"
            calls = [
                {"id": "call_1", "type": "function", "function": {"name": "HassSetPosition", "arguments": {"name": name, "area": area, "position": pos}}},
                {"id": "call_2", "type": "function", "function": {"name": "HassTurnOff", "arguments": {"name": "Ventilador do escritório", "area": "Escritório", "domain": ["fan"]}}},
            ]
        else:
            user_txt = phrase_pos
            calls = [{"id": "call_1", "type": "function", "function": {"name": "HassSetPosition", "arguments": {"name": name, "area": area, "position": pos}}}]
        out.append({
            "category": "v4_cover_position",
            "source": "programmatic",
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_txt},
                {"role": "assistant", "content": "", "tool_calls": calls},
            ],
        })

    # 3) ~50 exemplos de multi_turn_followup com HassClimateSetTemperature
    ac_targets = [
        ("Ar-condicionado do quarto", "Quarto", "ar-condicionado do quarto"),
        ("Ar-condicionado da sala", "Sala", "ar da sala"),
        ("Ar-condicionado da suíte", "Suíte", "ar da suíte"),
        ("Ar-condicionado do escritório", "Escritório", "ar do escritório"),
    ]
    for _ in range(50):
        name, area, phrase = rng.choice(ac_targets)
        devices = b.build_virtual_home(rng, banks, include_real_home=False)
        sys_prompt = b.make_system_prompt(rng, banks, devices)
        sys_prompt += f"\n- names: {name}\n  domain: climate\n  areas: {area}\n  state: 'off'"
        t1 = rng.choice([22, 23, 24])
        t2 = rng.choice([19, 20, 21, 22, 25])
        if t2 == t1:
            t2 = 20
        follow = rng.choice([
            f"Bota ele em {t2} graus",
            f"Coloca ele em {t2}",
            f"Muda para {t2} graus",
            f"Deixa em {t2} graus agora",
            f"Abaixa pra {t2} graus",
        ])
        out.append({
            "category": "v4_climate_followup",
            "source": "programmatic",
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": f"Coloca o {phrase} em {t1} graus"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "HassClimateSetTemperature", "arguments": {"name": name, "area": area, "temperature": t1}}}]},
                {"role": "tool", "tool_call_id": "call_1", "name": "HassClimateSetTemperature", "content": json.dumps({"success": True, "temperature": t1}, ensure_ascii=False)},
                {"role": "assistant", "content": f"Pronto, coloquei o {phrase} em {t1} graus."},
                {"role": "user", "content": follow},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "call_2", "type": "function", "function": {"name": "HassClimateSetTemperature", "arguments": {"name": name, "area": area, "temperature": t2}}}]},
            ],
        })
    return out


def load_eval_user_prompts() -> set[str]:
    prompts = set()
    for path in (b.EVAL_PATH, EVAL_V2_PATH, EVAL_V3_PATH):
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

    # Exemplos cirúrgicos v4 (cores PT->EN, HassSetPosition, multi-turn AC)
    raw_examples.extend(generate_v4_targeted_examples(rng, banks))

    # Exemplos destilados via NanoGPT (padrão + hard, formato neutro, quando disponíveis)
    distilled_loaded = []
    if not args.no_distilled:
        distilled_loaded.extend(b.load_distilled_examples(args.distilled_path))
        if b.DISTILLED_HARD_PATH.exists():
            distilled_loaded.extend(b.load_distilled_examples(b.DISTILLED_HARD_PATH))
    raw_examples.extend(distilled_loaded)
    raw_examples = [sanitize_example_args(ex) for ex in raw_examples]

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
