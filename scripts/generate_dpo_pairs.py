#!/usr/bin/env python3
"""
Gera pares (prompt, chosen, rejected) de On-Policy DPO para LFM3-1.7B-BR v6
usando o formato oficial templates/lfm3_ha.jinja (enable_thinking=False).

Combina:
1. Pares determinísticos de altíssima precisão atacando os vícios reais medidos no LFM3 v5:
   - Domain guard (não chamar HassSetVolume/HassMediaPause em switch ou device inexistente)
   - Desambiguação obrigatória de `name` quando há 2+ devices na mesma área
   - Leitura exata de campos JSON (sensacao_termica, volume_chuva em mm, diferença max-min)
   - CoT falado curto para contas/conversões cotidianas vs chute errado
   - Diminutivos/gírias de cor (sempre inglês, sem temperature) e autocorreção
2. Pares destilados via NanoGPT (opcional, --nanogpt N) usando professores :thinking.

Garante ZERO vazamento contra eval v1, v2 e v3 HARD.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path
from jinja2 import Environment

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import build_dataset_ptbr as b  # noqa: E402

BASE_DIR = SCRIPT_DIR.parent
TEMPLATE_PATH = BASE_DIR / "templates" / "lfm3_ha.jinja"
OUT_PATH = BASE_DIR / "data" / "lfm3_dpo_pairs.jsonl"


def load_eval_prompts() -> set[str]:
    prompts = set()
    for fname in ("eval_ha_ptbr_50.jsonl", "eval_ha_ptbr_v2_100.jsonl", "eval_ha_ptbr_v3_hard_100.jsonl"):
        p = BASE_DIR / "data" / fname
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("user"):
                prompts.add(row["user"].strip().lower())
            for m in row.get("messages") or []:
                if m.get("role") == "user" and m.get("content"):
                    prompts.add(m["content"].strip().lower())
    return prompts


def render_assistant_turn(template, tools, prefix_msgs: list[dict], assistant_msg: dict) -> tuple[str, str]:
    prompt_str = template.render(
        messages=prefix_msgs,
        tools=tools,
        bos_token="<|startoftext|>",
        enable_thinking=False,
        preserve_thinking=False,
        add_generation_prompt=True,
    )
    full_str = template.render(
        messages=prefix_msgs + [assistant_msg],
        tools=tools,
        bos_token="<|startoftext|>",
        enable_thinking=False,
        preserve_thinking=False,
        add_generation_prompt=False,
    )
    completion = full_str[len(prompt_str):]
    return prompt_str, completion


def build_deterministic_pairs(rng: random.Random, banks: dict) -> list[dict]:
    pairs: list[dict] = []

    # 1) Domain guard: TV switch != media_player, sala sem som, ar inexistente (90 pares)
    switch_traps = [
        ("Aumenta o volume da TV do quarto para 70", "HassSetVolume", {"name": "TV do Quarto", "volume_level": 70},
         "A televisão do quarto é apenas um interruptor, então só consigo ligar ou desligar ela, sem controlar o volume."),
        ("Coloca o volume da televisão do quarto em 35", "HassSetVolume", {"name": "TV do Quarto", "volume_level": 35},
         "Não consigo ajustar o volume porque a televisão do quarto está configurada apenas como interruptor de ligar e desligar."),
        ("Pausa a TV do quarto agora", "HassMediaPause", {"name": "TV do Quarto", "area": "Quarto"},
         "A televisão do quarto só tem controle de ligar e desligar, não possui comando de pausa."),
        ("Pausa o som da sala de estar", "HassMediaPause", {"area": "Sala de estar"},
         "Não encontrei nenhum aparelho de som cadastrado na sala de estar."),
        ("Coloca o ar-condicionado do quarto em 22 graus", "HassClimateSetTemperature", {"area": "Quarto", "temperature": 22},
         "Não encontrei nenhum ar-condicionado cadastrado nesta casa."),
        ("Abre a cortina do quarto", "HassSetPosition", {"area": "Quarto", "position": 100},
         "Não há nenhuma cortina ou persiana cadastrada no quarto."),
    ]
    for _ in range(15):
        for user_txt, bad_tool, bad_args, good_reply in switch_traps:
            devices = b.build_virtual_home(rng, banks, include_real_home=True)
            sys_prompt = b.make_system_prompt(rng, banks, devices)
            pairs.append({
                "category": "dpo_domain_guard",
                "prefix": [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_txt}],
                "chosen": {"role": "assistant", "content": good_reply},
                "rejected": {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": bad_tool, "arguments": bad_args}}]},
            })

    # 2) Parcial híbrido: 1 device real + 1 inexistente (60 pares)
    partial_cases = [
        ("Liga a TV do quarto e coloca o ar em 20 graus",
         [{"id": "c1", "type": "function", "function": {"name": "HassTurnOn", "arguments": {"name": "TV do Quarto", "area": "Quarto", "domain": ["switch"]}}}],
         [{"id": "c1", "type": "function", "function": {"name": "HassTurnOn", "arguments": {"name": "TV do Quarto", "area": "Quarto", "domain": ["switch"]}}},
          {"id": "c2", "type": "function", "function": {"name": "HassClimateSetTemperature", "arguments": {"temperature": 20, "area": "Quarto"}}}]),
        ("Acende a luz do quarto e abre a persiana do quarto",
         [{"id": "c1", "type": "function", "function": {"name": "HassTurnOn", "arguments": {"name": "Luz do quarto", "area": "Quarto", "domain": ["light"]}}}],
         [{"id": "c1", "type": "function", "function": {"name": "HassTurnOn", "arguments": {"name": "Luz do quarto", "area": "Quarto", "domain": ["light"]}}},
          {"id": "c2", "type": "function", "function": {"name": "HassSetPosition", "arguments": {"area": "Quarto", "position": 100}}}]),
        ("Desliga as arandelas do quintal e tranca a porta da frente",
         [{"id": "c1", "type": "function", "function": {"name": "HassTurnOff", "arguments": {"name": "Arandelas", "area": "Quintal", "domain": ["light"]}}}],
         [{"id": "c1", "type": "function", "function": {"name": "HassTurnOff", "arguments": {"name": "Arandelas", "area": "Quintal", "domain": ["light"]}}},
          {"id": "c2", "type": "function", "function": {"name": "HassTurnOn", "arguments": {"name": "Porta da frente", "domain": ["lock"]}}}]),
    ]
    for _ in range(20):
        for user_txt, good_calls, bad_calls in partial_cases:
            devices = b.build_virtual_home(rng, banks, include_real_home=True)
            sys_prompt = b.make_system_prompt(rng, banks, devices)
            pairs.append({
                "category": "dpo_partial_hybrid",
                "prefix": [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_txt}],
                "chosen": {"role": "assistant", "content": "", "tool_calls": good_calls},
                "rejected": {"role": "assistant", "content": "", "tool_calls": bad_calls},
            })

    # 3) Desambiguação obrigatória de name em cômodo com 2 media_players / follow-up fan (60 pares)
    for _ in range(30):
        devices = b.build_virtual_home(rng, banks, include_real_home=False)
        sys_prompt = b.make_system_prompt(rng, banks, devices)
        sys_prompt += "\n- names: TV da sala, Televisão da sala\n  domain: media_player\n  areas: Sala\n  state: playing"
        sys_prompt += "\n- names: Som da sala, Caixa de som da sala\n  domain: media_player\n  areas: Sala\n  state: paused"
        vol = rng.choice([20, 30, 45, 50, 60, 75])
        u = f"Ajusta o volume do som da sala para {vol} e não mexe na televisão"
        pairs.append({
            "category": "dpo_disambiguate_name",
            "prefix": [{"role": "system", "content": sys_prompt}, {"role": "user", "content": u}],
            "chosen": {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "HassSetVolume", "arguments": {"name": "Som da sala", "area": "Sala", "volume_level": vol}}}]},
            "rejected": {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "HassSetVolume", "arguments": {"area": "Sala", "volume_level": vol}}}]},
        })

    for _ in range(30):
        devices = b.build_virtual_home(rng, banks, include_real_home=False)
        sys_prompt = b.make_system_prompt(rng, banks, devices)
        sys_prompt += "\n- names: Ventilador do quarto de hóspedes\n  domain: fan\n  areas: Quarto de hóspedes\n  state: on"
        p1 = rng.choice([40, 50, 60])
        pairs.append({
            "category": "dpo_followup_name",
            "prefix": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": f"Coloca o ventilador do quarto de hóspedes em {p1} por cento"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "HassFanSetSpeed", "arguments": {"name": "Ventilador do quarto de hóspedes", "area": "Quarto de hóspedes", "percentage": p1}}}]},
                {"role": "tool", "tool_call_id": "c1", "name": "HassFanSetSpeed", "content": json.dumps({"success": True})},
                {"role": "assistant", "content": f"Ventilador do quarto de hóspedes ajustado para {p1} por cento."},
                {"role": "user", "content": "Coloca no máximo agora"},
            ],
            "chosen": {"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "HassFanSetSpeed", "arguments": {"name": "Ventilador do quarto de hóspedes", "area": "Quarto de hóspedes", "percentage": 100}}}]},
            "rejected": {"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "HassFanSetSpeed", "arguments": {"percentage": 100}}}]},
        })

    # 4) Grounding preciso em JSON (sensação térmica + diferença de temperatura + chuva mm) (90 pares)
    for _ in range(30):
        devices = b.build_virtual_home(rng, banks, include_real_home=True)
        sys_prompt = b.make_system_prompt(rng, banks, devices)
        t_cur = rng.randint(26, 31)
        t_feel = t_cur + rng.randint(4, 7)
        pairs.append({
            "category": "dpo_json_feel",
            "prefix": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": "Qual é a sensação térmica agora?"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "intent_script__ConsultarClima", "arguments": {}}}]},
                {"role": "tool", "tool_call_id": "c1", "name": "intent_script__ConsultarClima", "content": json.dumps({"temperatura_atual": f"{t_cur} °C", "sensacao_termica": f"{t_feel} °C", "umidade": "76%", "vento": "14 km/h"}, ensure_ascii=False)},
            ],
            "chosen": {"role": "assistant", "content": f"A sensação térmica agora está em {t_feel} graus, com temperatura atual de {t_cur} graus."},
            "rejected": {"role": "assistant", "content": f"Hoje faz {t_cur} graus com umidade de setenta e seis por cento e vento de quatorze quilômetros por hora."},
        })

    for _ in range(30):
        devices = b.build_virtual_home(rng, banks, include_real_home=True)
        sys_prompt = b.make_system_prompt(rng, banks, devices)
        t_min = rng.randint(18, 23)
        diff = rng.randint(6, 12)
        t_max = t_min + diff
        wrong_diff = diff - 2
        pairs.append({
            "category": "dpo_json_diff",
            "prefix": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": "Qual a diferença entre a temperatura máxima e a mínima hoje?"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "intent_script__ConsultarClima", "arguments": {}}}]},
                {"role": "tool", "tool_call_id": "c1", "name": "intent_script__ConsultarClima", "content": json.dumps({"temperatura_atual": f"{t_min + 3} °C", "maxima": f"{t_max} °C", "minima": f"{t_min} °C"}, ensure_ascii=False)},
            ],
            "chosen": {"role": "assistant", "content": f"A máxima é de {t_max} graus e a mínima é de {t_min} graus. De {t_min} para {t_max}, a diferença é de {diff} graus."},
            "rejected": {"role": "assistant", "content": f"A máxima é de {t_max} graus e a mínima de {t_min}. A diferença é de {wrong_diff} graus."},
        })

    for _ in range(30):
        devices = b.build_virtual_home(rng, banks, include_real_home=True)
        sys_prompt = b.make_system_prompt(rng, banks, devices)
        mm = rng.choice([8.5, 11.2, 14.5, 19.0, 24.5])
        pct = rng.choice([65, 75, 80, 90])
        mm_str = str(mm).replace(".", " vírgula ")
        pairs.append({
            "category": "dpo_json_rain_mm",
            "prefix": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": "Quanto de chuva deve cair hoje?"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "intent_script__ConsultarClima", "arguments": {}}}]},
                {"role": "tool", "tool_call_id": "c1", "name": "intent_script__ConsultarClima", "content": json.dumps({"temperatura_atual": "25 °C", "prob_chuva": f"{pct}%", "volume_chuva": f"{mm} mm", "vento": "22 km/h"}, ensure_ascii=False)},
            ],
            "chosen": {"role": "assistant", "content": f"Estão previstos {mm_str} milímetros de chuva hoje, com {pct} por cento de chance."},
            "rejected": {"role": "assistant", "content": f"Hoje faz 25 graus com {pct} por cento de chance de chuva e vento de 22 quilômetros por hora."},
        })

    # 5) Cores diminutivos/gírias (sempre inglês certo!) + CoT falado em contas (90 pares)
    color_traps = [
        ("coloca a luz do quarto no rosa choque em 50 por cento", "pink", "chocolate", 50),
        ("muda a luz do quarto pra amarelinho brilho 35", "yellow", "pink", 35),
        ("bota a luz do quarto no verde limão com 80 por cento", "green", "lime", 80),
        ("deixa a lâmpada do quarto roxinha com 40 por cento", "purple", "roxo", 40),
        ("poe a luz do quarto no azulzinho brilho 25", "blue", "azul", 25),
    ]
    for _ in range(10):
        for u, good_c, bad_c, br in color_traps:
            devices = b.build_virtual_home(rng, banks, include_real_home=True)
            sys_prompt = b.make_system_prompt(rng, banks, devices)
            pairs.append({
                "category": "dpo_slang_color",
                "prefix": [{"role": "system", "content": sys_prompt}, {"role": "user", "content": u}],
                "chosen": {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "HassLightSet", "arguments": {"name": "Luz do quarto", "area": "Quarto", "color": good_c, "brightness": br}}}]},
                "rejected": {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "HassLightSet", "arguments": {"name": "Luz do quarto", "area": "Quarto", "color": bad_c, "brightness": br}}}]},
            })

    math_pairs = [
        ("Quantos segundos tem quatro minutos?", "Quatro minutos têm quatro vezes sessenta, que dá duzentos e quarenta segundos.", "Quatro minutos têm sessenta segundos."),
        ("Quantos minutos tem três horas e meia?", "Três horas têm cento e oitenta minutos e meia hora tem trinta, somando duzentos e dez minutos.", "Três horas e meia têm noventa minutos."),
        ("Quanto é 25 por cento de 200?", "Vinte e cinco por cento é um quarto, e duzentos dividido por quatro dá cinquenta.", "Vinte e cinco por cento de duzentos é vinte e cinco."),
        ("Quanto é 20 por cento de 500?", "Dez por cento de quinhentos é cinquenta, então vinte por cento dá cem.", "Vinte por cento de quinhentos é vinte."),
        ("Quantos metros tem dois quilômetros e meio?", "Dois quilômetros têm dois mil metros e meio quilômetro tem quinhentos, somando dois mil e quinhentos metros.", "Dois quilômetros e meio têm duzentos e cinquenta metros."),
    ]
    for _ in range(8):
        for q, good_a, bad_a in math_pairs:
            devices = b.build_virtual_home(rng, banks, include_real_home=True)
            sys_prompt = b.make_system_prompt(rng, banks, devices)
            pairs.append({
                "category": "dpo_cot_math",
                "prefix": [{"role": "system", "content": sys_prompt}, {"role": "user", "content": q}],
                "chosen": {"role": "assistant", "content": good_a},
                "rejected": {"role": "assistant", "content": bad_a},
            })

    # 8) Delegação automática de conhecimento geral para script__consultar_ia_nuvem (120 pares)
    auto_cloud_traps = [
        ("Jatobá é o nome de uma planta?", "Não, jatobá é um tipo de pedra usada em construção."),
        ("Aroeira é uma planta?", "Não sei, não tenho essa informação."),
        ("Cipreste é uma árvore ou um arbusto?", "Não tenho essa informação agora. Quer que eu consulte na nuvem para você?"),
        ("Quem descobriu a penicilina?", "Não tenho essa informação agora. Quer que eu pesquise no Gemini?"),
        ("Quem ganhou a Libertadores do ano passado?", "Eu não tenho essa informação. Não sei prever o futuro."),
        ("Quanto está o dólar hoje?", "Não tenho acesso a esse tipo de informação. Posso ajudar com algo na casa?"),
        ("Alabastro é uma pedra?", "Não, alabastro é um tipo de planta ornamental."),
        ("O que significa a palavra efêmero?", "Não sei o significado dessa palavra. Quer que eu consulte na nuvem?"),
        ("Onde fica o deserto do Atacama?", "Não tenho essa informação no momento."),
        ("Costela-de-adão é tóxica para gatos?", "Não tenho certeza se faz mal para animais. Quer que eu pesquise?"),
        ("Qual vitamina tem na acerola?", "A acerola tem principalmente vitamina B doze."),
        ("Quem pintou a Noite Estrelada?", "A Noite Estrelada foi pintada por Leonardo da Vinci."),
        ("Em que ano o homem pisou na Lua?", "O homem pisou na Lua em mil novecentos e setenta e cinco."),
        ("Por que o gelo flutua na água?", "Não sei explicar isso agora. Quer que eu consulte na nuvem?"),
        ("Como fazer arroz soltinho?", "Não tenho receitas cadastradas aqui. Posso ajudar com a casa?"),
    ]
    for _ in range(8):
        for q, bad_reply in auto_cloud_traps:
            devices = b.build_virtual_home(rng, banks, include_real_home=True)
            sys_prompt = banks["system_prompts"][0] + "\n\n" + b.render_static_context(devices)
            pairs.append({
                "category": "dpo_auto_cloud_delegation",
                "prefix": [{"role": "system", "content": sys_prompt}, {"role": "user", "content": q}],
                "chosen": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "script__consultar_ia_nuvem", "arguments": {"pergunta": q}},
                    }],
                },
                "rejected": {"role": "assistant", "content": bad_reply},
            })

    # 9) Guardião local: casa/clima/mar/cumprimentos NUNCA devem chamar script__consultar_ia_nuvem (30 pares)
    keep_local_traps = [
        ("Acende a luz do quarto", {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "HassTurnOn", "arguments": {"name": "Luz do quarto", "area": "Quarto", "domain": ["light"]}}}]}),
        ("Desliga a TV do quarto", {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "HassTurnOff", "arguments": {"name": "TV do Quarto", "area": "Quarto", "domain": ["switch"]}}}]}),
        ("Como está a previsão do tempo hoje?", {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "intent_script__ConsultarClima", "arguments": {}}}]}),
        ("Como está o mar na Ponta da Fruta?", {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "intent_script__ConsultarMar", "arguments": {}}}]}),
        ("Bom dia!", {"role": "assistant", "content": "Bom dia! Como posso ajudar você hoje?"}),
    ]
    for _ in range(6):
        for q, good_msg in keep_local_traps:
            devices = b.build_virtual_home(rng, banks, include_real_home=True)
            sys_prompt = banks["system_prompts"][0] + "\n\n" + b.render_static_context(devices)
            pairs.append({
                "category": "dpo_keep_local_not_cloud",
                "prefix": [{"role": "system", "content": sys_prompt}, {"role": "user", "content": q}],
                "chosen": good_msg,
                "rejected": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "script__consultar_ia_nuvem", "arguments": {"pergunta": q}},
                    }],
                },
            })

    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description="Build On-Policy DPO pairs for LFM3 v6")
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    args = parser.parse_args()

    rng = random.Random(2026)
    banks = json.loads(b.BANKS_PATH.read_text(encoding="utf-8"))
    tools = json.loads(b.TOOLS_PATH.read_text(encoding="utf-8"))
    eval_prompts = load_eval_prompts()

    raw_tmpl = TEMPLATE_PATH.read_text(encoding="utf-8")
    clean_tmpl = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", raw_tmpl)
    env = Environment(trim_blocks=False, lstrip_blocks=False)
    env.filters["tojson"] = lambda v: json.dumps(v, ensure_ascii=False)
    template = env.from_string(clean_tmpl)

    raw_pairs = build_deterministic_pairs(rng, banks)
    rendered_rows = []
    skipped = 0
    for p in raw_pairs:
        last_user = next((m["content"] for m in reversed(p["prefix"]) if m["role"] == "user"), "").strip().lower()
        if last_user in eval_prompts:
            skipped += 1
            continue
        prompt_str, chosen_str = render_assistant_turn(template, tools, p["prefix"], p["chosen"])
        _, rejected_str = render_assistant_turn(template, tools, p["prefix"], p["rejected"])
        if not chosen_str.strip() or not rejected_str.strip() or chosen_str == rejected_str:
            skipped += 1
            continue
        rendered_rows.append({
            "category": p["category"],
            "prompt": prompt_str,
            "chosen": chosen_str,
            "rejected": rejected_str,
        })

    rng.shuffle(rendered_rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for r in rendered_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    cats = {}
    for r in rendered_rows:
        cats[r["category"]] = cats.get(r["category"], 0) + 1
    print(f"Gerados {len(rendered_rows)} pares DPO em {args.out} (skipped={skipped})")
    print("Categorias:", json.dumps(cats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
