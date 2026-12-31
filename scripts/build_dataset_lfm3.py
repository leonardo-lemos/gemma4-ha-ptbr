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
    # 4) ~100 exemplos de CoT falado curto em PT-BR (contas cotidianas, conversões e diferença de temperatura)
    cot_math_templates = [
        # Minutos <-> segundos
        ("Quantos segundos tem dois minutos?", "Dois minutos têm duas vezes sessenta, que dá cento e vinte segundos."),
        ("Quantos segundos tem quatro minutos?", "Quatro minutos têm quatro vezes sessenta, que dá duzentos e quarenta segundos."),
        ("Quantos segundos tem cinco minutos?", "Cinco minutos têm cinco vezes sessenta, que dá trezentos segundos."),
        ("Quantos segundos tem um minuto e meio?", "Um minuto tem sessenta segundos e meio minuto tem trinta, então dá noventa segundos."),
        ("Quantos segundos tem dois minutos e meio?", "Dois minutos têm cento e vinte segundos e meio minuto tem trinta, somando cento e cinquenta segundos."),
        # Horas <-> minutos
        ("Quantos minutos tem uma hora e meia?", "Uma hora tem sessenta minutos e meia hora tem trinta, então dá noventa minutos."),
        ("Quantos minutos tem três horas?", "Três horas têm três vezes sessenta, que dá cento e oitenta minutos."),
        ("Quantos minutos tem três horas e meia?", "Três horas têm cento e oitenta minutos e meia hora tem trinta, somando duzentos e dez minutos."),
        ("Quantos minutos tem quatro horas?", "Quatro horas têm quatro vezes sessenta, que dá duzentos e quarenta minutos."),
        ("Quantos minutos tem meia hora?", "Meia hora é metade de sessenta, então são trinta minutos."),
        # Quilômetros <-> metros
        ("Quantos metros tem dois quilômetros?", "Dois quilômetros têm duas vezes mil, que dá dois mil metros."),
        ("Quantos metros tem dois quilômetros e meio?", "Dois quilômetros têm dois mil metros e meio quilômetro tem quinhentos, somando dois mil e quinhentos metros."),
        ("Quantos metros tem três quilômetros e meio?", "Três quilômetros têm três mil metros e meio quilômetro tem quinhentos, somando três mil e quinhentos metros."),
        ("Quantos metros tem meio quilômetro?", "Meio quilômetro é metade de mil, então são quinhentos metros."),
        ("Quantos metros tem quatro quilômetros?", "Quatro quilômetros têm quatro vezes mil, que dá quatro mil metros."),
        # Porcentagens cotidianas
        ("Quanto é 10 por cento de 300?", "Dez por cento de trezentos é trezentos dividido por dez, que dá trinta."),
        ("Quanto é 20 por cento de 500?", "Dez por cento de quinhentos é cinquenta, então vinte por cento dá cem."),
        ("Quanto é 25 por cento de 200?", "Vinte e cinco por cento é um quarto, e duzentos dividido por quatro dá cinquenta."),
        ("Quanto é 25 por cento de 800?", "Vinte e cinco por cento é um quarto, e oitocentos dividido por quatro dá duzentos."),
        ("Quanto é 50 por cento de 340?", "Cinquenta por cento é metade, e metade de trezentos e quarenta é cento e setenta."),
        ("Quanto é 15 por cento de 400?", "Dez por cento de quatrocentos é quarenta e cinco por cento é vinte, somando sessenta."),
        ("Quanto é 30 por cento de 200?", "Dez por cento de duzentos é vinte, então três vezes vinte dá sessenta."),
        ("Quanto é 10 por cento de 150?", "Dez por cento de cento e cinquenta é cento e cinquenta dividido por dez, que dá quinze."),
        ("Quanto é 20 por cento de 250?", "Dez por cento de duzentos e cinquenta é vinte e cinco, então o dobro dá cinquenta."),
        ("Quanto é 50 por cento de 90?", "Cinquenta por cento é metade, e metade de noventa é quarenta e cinco."),
    ]
    for _ in range(3):
        for q, a in cot_math_templates:
            devices = b.build_virtual_home(rng, banks, include_real_home=(rng.random() < 0.5))
            sys_prompt = b.make_system_prompt(rng, banks, devices)
            out.append({
                "category": "v6_cot_math_ptbr",
                "source": "programmatic",
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": a},
                ],
            })

    # 4b) ~30 exemplos de leitura exata de sensacao_termica e diferença máxima - mínima no JSON de clima
    for _ in range(30):
        devices = b.build_virtual_home(rng, banks, include_real_home=True)
        sys_prompt = b.make_system_prompt(rng, banks, devices)
        t_min = rng.randint(18, 24)
        diff = rng.randint(5, 13)
        t_max = t_min + diff
        t_cur = rng.randint(t_min + 1, t_max - 1)
        t_feel = t_cur + rng.randint(2, 6)
        if rng.random() < 0.5:
            q = rng.choice([
                "Qual a diferença entre a temperatura máxima e a mínima hoje?",
                "Quantos graus varia a temperatura hoje entre mínima e máxima?",
                "Qual a amplitude térmica de hoje?",
            ])
            a = f"A máxima é de {t_max} graus e a mínima é de {t_min} graus. De {t_min} para {t_max}, a diferença é de {diff} graus."
        else:
            q = rng.choice([
                "Qual está a sensação térmica agora?",
                "Qual é a sensação térmica lá fora?",
                "Quanto tá a sensação térmica hoje?",
            ])
            a = f"A temperatura atual é de {t_cur} graus, mas a sensação térmica está em {t_feel} graus."
        out.append({
            "category": "v6_json_field_math",
            "source": "programmatic",
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": q},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "intent_script__ConsultarClima", "arguments": {}}}]},
                {"role": "tool", "tool_call_id": "c1", "name": "intent_script__ConsultarClima", "content": json.dumps({"temperatura_atual": f"{t_cur} °C", "sensacao_termica": f"{t_feel} °C", "maxima": f"{t_max} °C", "minima": f"{t_min} °C", "prob_chuva": "20%"}, ensure_ascii=False)},
                {"role": "assistant", "content": a},
            ],
        })

    # 5) ~50 exemplos de diminutivos/gírias de cor + pedidos informais de hora (GetDateTime)
    slang_colors = [
        ("rosa choque", "pink"), ("rosinha", "pink"), ("amarelinho", "yellow"), ("amarelo claro", "yellow"),
        ("azulzinho", "blue"), ("azul marinho", "blue"), ("verde limão", "green"), ("verdinho", "green"),
        ("roxinho", "purple"), ("lilás", "purple"), ("vermelhinho", "red"), ("laranjinha", "orange"),
    ]
    for _ in range(35):
        devices = b.build_virtual_home(rng, banks, include_real_home=True)
        sys_prompt = b.make_system_prompt(rng, banks, devices)
        pt_col, en_col = rng.choice(slang_colors)
        br = rng.choice([20, 30, 35, 40, 50, 60, 75, 80])
        u = rng.choice([
            f"coloca a luz do quarto no {pt_col} com brilho {br} por cento",
            f"bota a lampada do quarto {pt_col} em {br} por cento",
            f"muda a cor da luz do quarto pra {pt_col} brilho {br}",
        ])
        out.append({
            "category": "v6_slang_colors",
            "source": "programmatic",
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": u},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "HassLightSet", "arguments": {"name": "Luz do quarto", "area": "Quarto", "color": en_col, "brightness": br}}}]},
            ],
        })

    informal_time = [
        "fala as horas aí mano", "que hora é agora parceiro", "me vê a hora aí",
        "quantas horas são agora aí", "sabe me dizer que horas são", "fala a hora exata",
        "que horas são aí meu amigo", "me diz a hora agora", "tá dando que horas",
    ]
    for u in informal_time:
        devices = b.build_virtual_home(rng, banks, include_real_home=True)
        sys_prompt = b.make_system_prompt(rng, banks, devices)
        out.append({
            "category": "v6_informal_datetime",
            "source": "programmatic",
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": u},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "GetDateTime", "arguments": {}}}]},
            ],
        })

    # 6) ~40 exemplos de when2call switch vs media_player + name obrigatório quando há 2 media_players na sala
    for _ in range(20):
        devices = b.build_virtual_home(rng, banks, include_real_home=True)
        sys_prompt = b.make_system_prompt(rng, banks, devices)
        u = rng.choice([
            "Aumenta o volume da TV do quarto para 60",
            "Abaixa o volume da televisão do quarto para 20",
            "Pausa a TV do quarto",
            "Coloca a música da sala no volume 30",
            "Despausa o som da sala de estar",
        ])
        if "TV" in u or "televisão" in u:
            ans = "A televisão do quarto está cadastrada apenas como interruptor, então eu só consigo ligar ou desligar ela, não controlar volume ou reprodução."
        else:
            ans = "Não encontrei nenhum aparelho de som ou música cadastrado na sala."
        out.append({
            "category": "v6_domain_guard",
            "source": "programmatic",
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": u},
                {"role": "assistant", "content": ans},
            ],
        })

    for _ in range(20):
        devices = b.build_virtual_home(rng, banks, include_real_home=False)
        sys_prompt = b.make_system_prompt(rng, banks, devices)
        sys_prompt += "\n- names: TV da sala, Televisão da sala\n  domain: media_player\n  areas: Sala\n  state: playing"
        sys_prompt += "\n- names: Som da sala, Caixa de som da sala\n  domain: media_player\n  areas: Sala\n  state: paused"
        vol = rng.choice([25, 35, 40, 55, 65, 75])
        if rng.random() < 0.5:
            u = f"Coloca o volume do som da sala em {vol} e deixa a TV quieta"
            target_name = "Som da sala"
        else:
            u = f"Ajusta o volume da TV da sala para {vol} sem mexer no som"
            target_name = "TV da sala"
        out.append({
            "category": "v6_disambiguate_media",
            "source": "programmatic",
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": u},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "HassSetVolume", "arguments": {"name": target_name, "area": "Sala", "volume_level": vol}}}]},
            ],
        })

    return out


V7_AUTO_CLOUD_BANK = [
    # Botânica / plantas / animais (inclui nomes próprios/raros que nunca podem ser distorcidos)
    ("Jatobá é o nome de uma planta?", "Sim, jatobá é uma árvore nativa do Brasil muito conhecida pela madeira resistente e pelo fruto de polpa farinhenta."),
    ("Aroeira é uma planta?", "Sim, aroeira é uma árvore nativa da América do Sul muito usada na arborização e na medicina popular."),
    ("Cipreste é uma árvore ou um arbusto?", "O cipreste é uma árvore conífera de formato alongado, muito comum em jardins e regiões de clima temperado."),
    ("Ipê-amarelo é uma árvore nativa do Brasil?", "Sim, o ipê-amarelo é uma árvore nativa do Brasil conhecida pela floração amarela vibrante no inverno e na primavera."),
    ("Araucária dá fruto comestível?", "Sim, a araucária produz o pinhão, uma semente comestível muito tradicional na culinária do Sul do Brasil."),
    ("Bromélia precisa de sol direto?", "A maioria das bromélias prefere meia-sombra e boa luminosidade indireta, embora algumas espécies tolerem sol pleno."),
    ("Costela-de-adão é tóxica para gatos?", "Sim, a costela-de-adão contém cristais de oxalato de cálcio que causam irritação oral e vômitos em gatos e cães."),
    ("Babosa serve para quê?", "A babosa é uma planta suculenta muito usada para hidratar a pele, aliviar pequenas queimaduras e cuidar dos cabelos."),
    ("Manjericão precisa de bastante sol?", "Sim, o manjericão precisa de pelo menos quatro horas de sol direto por dia e regas regulares sem encharcar."),
    ("Pau-brasil é uma árvore em extinção?", "Sim, o pau-brasil é uma árvore nativa da Mata Atlântica classificada como ameaçada de extinção."),
    ("Samambaia gosta de umidade?", "Sim, as samambaias preferem ambientes úmidos, solo levemente molhado e luz indireta."),
    ("Ornitorrinco é um mamífero?", "Sim, o ornitorrinco é um mamífero semiaquático da Austrália que bota ovos e amamenta os filhotes."),
    ("Qual é o animal terrestre mais rápido do mundo?", "O animal terrestre mais rápido do mundo é o guepardo, que pode ultrapassar cem quilômetros por hora em corridas curtas."),
    ("Baleia é peixe ou mamífero?", "A baleia é um mamífero marinho, pois respira ar pelos pulmões e amamenta seus filhotes."),
    # Notícias, esportes e fatos atualizados
    ("Quem ganhou a Libertadores do ano passado?", "O campeão mais recente da Copa Libertadores foi definido na final sul-americana da temporada passada."),
    ("Quanto está o dólar hoje?", "A cotação do dólar varia ao longo do dia conforme o mercado financeiro de câmbio."),
    ("Quem é o presidente da França atualmente?", "O presidente atual da França é o chefe de Estado eleito pelo voto popular para mandato de cinco anos."),
    ("Quando é o próximo eclipse solar visível no Brasil?", "O próximo eclipse solar visível no Brasil depende da trajetória da sombra lunar prevista pela astronomia."),
    ("Quem ganhou o Oscar de melhor filme recentemente?", "O vencedor mais recente do Oscar de melhor filme foi anunciado na cerimônia anual da Academia."),
    ("Qual time tem mais títulos da Champions League?", "O Real Madrid é o clube com mais títulos na história da Liga dos Campeões da Europa."),
    ("Quando foi a última Olimpíada de Verão?", "A última Olimpíada de Verão aconteceu em Paris, no ano de dois mil e vinte e quatro."),
    ("Qual é o preço médio da gasolina no Brasil hoje?", "O preço médio da gasolina varia por estado e é acompanhado semanalmente pela Agência Nacional do Petróleo."),
    # Definições, vocabulário e palavras raras
    ("O que significa a palavra efêmero?", "Efêmero significa algo passageiro, que dura muito pouco tempo."),
    ("Qual a diferença entre ratificar e retificar?", "Ratificar significa confirmar algo, enquanto retificar significa corrigir um erro."),
    ("O que quer dizer serendipidade?", "Serendipidade é a capacidade de fazer descobertas felizes e valiosas por acaso."),
    ("Alabastro é uma pedra?", "Sim, alabastro é um mineral translúcido e macio, muito usado em esculturas e objetos decorativos."),
    ("O que é um palíndromo?", "Um palíndromo é uma palavra ou frase que pode ser lida da mesma forma de trás para frente, como arara ou radar."),
    ("O que significa resiliência?", "Resiliência é a capacidade de se adaptar e se recuperar bem diante de dificuldades ou mudanças."),
    ("O que é uma metáfora?", "Metáfora é uma figura de linguagem que faz uma comparação implícita entre duas coisas diferentes sem usar a palavra como."),
    # História, geografia e cultura
    ("Quem descobriu a penicilina?", "A penicilina foi descoberta por Alexander Fleming em mil novecentos e vinte e oito."),
    ("Em que ano o homem pisou na Lua?", "O ser humano pisou na Lua pela primeira vez em vinte de julho de mil novecentos e sessenta e nove, na missão Apollo onze."),
    ("Qual é o rio mais longo do mundo?", "Os rios Nilo e Amazonas disputam o título de mais longo do mundo, ambos com mais de seis mil quilômetros de extensão."),
    ("Qual a população aproximada do Japão?", "O Japão tem cerca de cento e vinte e três milhões de habitantes."),
    ("Onde fica o deserto do Atacama?", "O deserto do Atacama fica no norte do Chile e é considerado o deserto não polar mais seco do mundo."),
    ("Quem pintou a Noite Estrelada?", "A Noite Estrelada foi pintada pelo artista holandês Vincent van Gogh em mil oitocentos e oitenta e nove."),
    ("Qual é o idioma oficial da Suíça?", "A Suíça tem quatro idiomas oficiais: alemão, francês, italiano e romanche."),
    ("Quando foi proclamada a independência do Brasil?", "A independência do Brasil foi proclamada em sete de setembro de mil oitocentos e vinte e dois."),
    ("Qual é o menor país do mundo?", "O menor país do mundo em área e população é o Vaticano, localizado dentro de Roma."),
    ("Qual é a montanha mais alta do mundo?", "A montanha mais alta do mundo acima do nível do mar é o Monte Everest, com oito mil oitocentos e quarenta e oito metros."),
    # Ciência, tecnologia, saúde e culinária
    ("Por que o gelo flutua na água?", "O gelo flutua porque a água se expande ao congelar, ficando menos densa no estado sólido do que no líquido."),
    ("O que é um transistor?", "Um transistor é um componente eletrônico semicondutor usado para amplificar ou chavear sinais elétricos em chips e computadores."),
    ("Qual a diferença entre vírus e bactéria?", "Bactérias são seres vivos unicelulares que podem ser tratados com antibióticos, enquanto vírus precisam invadir células para se multiplicar."),
    ("Como funciona um forno micro-ondas?", "O micro-ondas emite ondas eletromagnéticas que fazem as moléculas de água dos alimentos vibrarem rapidamente, gerando calor."),
    ("Qual vitamina tem em grande quantidade na acerola?", "A acerola é riquíssima em vitamina C, tendo muito mais concentração do que a laranja."),
    ("Como fazer arroz soltinho?", "Refogue o arroz bem lavado no óleo ou azeite, use duas medidas de água quente para uma de arroz e cozinhe em fogo baixo com a panela tampada."),
    ("Por que a cebola faz chorar?", "Ao cortar a cebola, ela libera um gás sulfuroso que reage com a umidade dos olhos e provoca irritação e lágrimas."),
    ("O que é um buraco de minhoca?", "Um buraco de minhoca é uma hipótese da física teórica que descreve um atalho conectando dois pontos distantes do espaço-tempo."),
    ("Qual é o metal mais leve da tabela periódica?", "O metal mais leve da tabela periódica é o lítio, muito usado em baterias recarregáveis."),
    ("Como funciona a energia solar fotovoltaica?", "Os painéis solares usam células de silício que convertem a luz do sol diretamente em corrente elétrica."),
    ("Para que serve o fermento biológico no pão?", "O fermento biológico produz gás carbônico ao consumir açúcares da massa, fazendo o pão crescer e ficar macio."),
]


def generate_v7_auto_cloud_examples(rng: random.Random, banks: dict) -> list[dict]:
    """Exemplos v7: delegação automática de conhecimento geral para script__consultar_ia_nuvem."""
    out = []
    explicit_prefixes = [
        "Pesquisa na nuvem ",
        "Pergunta pro Gemini ",
        "Consulta no Gemini ",
        "Vê na nuvem ",
    ]
    for idx in range(380):
        q, ans = V7_AUTO_CLOUD_BANK[idx % len(V7_AUTO_CLOUD_BANK)]
        devices = b.build_virtual_home(rng, banks, include_real_home=(idx % 2 == 0))
        # Usa majoritariamente o system prompt principal com regra de delegação automática
        if rng.random() < 0.8:
            sys_prompt = banks["system_prompts"][0] + "\n\n" + b.render_static_context(devices)
        else:
            sys_prompt = b.make_system_prompt(rng, banks, devices)

        # 80% pergunta direta sem mencionar Gemini/nuvem; 20% com prefixo explícito
        if idx % 5 == 0:
            pref = rng.choice(explicit_prefixes)
            user_msg = pref + q[0].lower() + q[1:]
        else:
            user_msg = q

        if rng.random() < 0.12:
            user_msg = b.add_stt_noise(user_msg, rng)

        tc_id = f"call_{rng.randint(1000, 9999)}"
        # Sempre passa a pergunta exata e limpa (sem corromper nomes próprios/palavras raras)
        out.append({
            "category": "v7_auto_cloud_delegation",
            "source": "programmatic",
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_msg},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": tc_id,
                        "type": "function",
                        "function": {
                            "name": "script__consultar_ia_nuvem",
                            "arguments": {"pergunta": q},
                        },
                    }],
                },
                {
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "name": "script__consultar_ia_nuvem",
                    "content": json.dumps({"result": {"resposta": ans}}, ensure_ascii=False),
                },
                {"role": "assistant", "content": ans},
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

    # Mantém local apenas cumprimentos e contas/conversões cotidianas (conhecimento geral vai para v7_auto_cloud_delegation)
    local_qa_keywords = ("bom dia", "boa noite", "obrigado", "quanto é", "quantos", "quantas", "minutos", "horas", "gramas", "quilo", "dias", "converter")
    qa_pool = [
        item for item in banks["general_qa_ptbr"]
        if any(k in item["u"].lower() for k in local_qa_keywords)
    ]
    for i in range(90):
        raw_examples.append(b.generate_qa_example(rng, banks, qa_pool[i % len(qa_pool)]))

    # Exemplos cirúrgicos v4/v6 (cores PT->EN, HassSetPosition, multi-turn AC, math CoT, domain guard)
    raw_examples.extend(generate_v4_targeted_examples(rng, banks))

    # Exemplos v7: delegação automática de conhecimento geral para script__consultar_ia_nuvem
    raw_examples.extend(generate_v7_auto_cloud_examples(rng, banks))

    # Exemplos destilados via NanoGPT (padrão + hard, formato neutro, quando disponíveis)
    distilled_loaded = []
    if not args.no_distilled:
        distilled_loaded.extend(b.load_distilled_examples(args.distilled_path))
        if b.DISTILLED_HARD_PATH.exists():
            distilled_loaded.extend(b.load_distilled_examples(b.DISTILLED_HARD_PATH))

    # v7: converte distilled_general_qa_ptbr factuais em delegação automática para script__consultar_ia_nuvem
    # (mantém local apenas contas/conversões simples e cumprimentos)
    math_or_greeting_kw = (
        "quanto é", "quantos minutos", "quantas horas", "quantos segundos",
        "quantos metros", "quantos centímetros", "quantos gramas", "quantos quilos",
        "raiz quadrada", "por cento", "multiplicado", "dividido", "bom dia",
        "boa tarde", "boa noite", "obrigado", "obrigada", "tudo bem",
    )
    converted_distilled = 0
    for ex in distilled_loaded:
        if ex.get("category") != "distilled_general_qa_ptbr":
            continue
        msgs = ex.get("messages") or []
        if len(msgs) != 3 or msgs[1].get("role") != "user" or msgs[2].get("role") != "assistant":
            continue
        u_txt = (msgs[1].get("content") or "").strip()
        a_txt = (msgs[2].get("content") or "").strip()
        if not u_txt or not a_txt or any(k in u_txt.lower() for k in math_or_greeting_kw):
            continue
        # Atualiza o system prompt para a regra v7 e converte para chamada automática à nuvem
        sys_txt = msgs[0].get("content") or ""
        if "Static Context:" in sys_txt:
            static_part = "Static Context:" + sys_txt.split("Static Context:", 1)[1]
            msgs[0]["content"] = banks["system_prompts"][0] + "\n\n" + static_part
        tc_id = f"call_{rng.randint(1000, 9999)}"
        ex["category"] = "v7_distilled_auto_cloud"
        ex["messages"] = [
            msgs[0],
            msgs[1],
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": tc_id,
                    "type": "function",
                    "function": {
                        "name": "script__consultar_ia_nuvem",
                        "arguments": {"pergunta": u_txt},
                    },
                }],
            },
            {
                "role": "tool",
                "tool_call_id": tc_id,
                "name": "script__consultar_ia_nuvem",
                "content": json.dumps({"result": {"resposta": a_txt}}, ensure_ascii=False),
            },
            {"role": "assistant", "content": a_txt},
        ]
        converted_distilled += 1
    print(f"Converted {converted_distilled} factual distilled_general_qa_ptbr -> v7_distilled_auto_cloud")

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
