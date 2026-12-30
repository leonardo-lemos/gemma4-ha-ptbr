#!/usr/bin/env python3
"""
Constrói o dataset de fine-tuning em pt-BR para Gemma 4 E2B + Home Assistant Assist.
- Usa exatamente templates/gemma4_ha.jinja (enable_thinking=False)
- Garante zero vazamento da suíte eval_ha_ptbr_50.jsonl
- Valida regras de TTS (zero markdown/siglas/emojis) e tool-calling (nunca device_class em luzes)
- Gera train_ha_ptbr.jsonl, val_ha_ptbr.jsonl e imatrix_calib_ptbr.txt
"""

import argparse
import json
import random
import re
from pathlib import Path
from jinja2 import Environment

BASE_DIR = Path(__file__).resolve().parent.parent
BANKS_PATH = BASE_DIR / "data" / "ptbr_banks.json"
TOOLS_PATH = BASE_DIR / "data" / "assist_tools.json"
EVAL_PATH = BASE_DIR / "data" / "eval_ha_ptbr_50.jsonl"
EVAL_V2_PATH = BASE_DIR / "data" / "eval_ha_ptbr_v2_100.jsonl"
EVAL_V3_PATH = BASE_DIR / "data" / "eval_ha_ptbr_v3_hard_100.jsonl"
DISTILLED_PATH = BASE_DIR / "data" / "distilled_ha_ptbr.jsonl"
DISTILLED_HARD_PATH = BASE_DIR / "data" / "distilled_hard_ha_ptbr.jsonl"
TEMPLATE_PATH = BASE_DIR / "templates" / "gemma4_ha.jinja"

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


def sanitize_light_args(ex: dict) -> dict:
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

TTS_BAD_PATTERNS = [
    r"[*_`#]",
    r"°\s*[CFcf]\b",
    r"\b\d+\s*%",
    r"\b\d+(?:[.,]\d+)?\s*km/h\b",
    r"\b\d+(?:[.,]\d+)?\s*mm\b",
    r"\b\d+(?:[.,]\d+)?\s*m\b",
    r"[\U0001F300-\U0001FAFF\u2600-\u27BF]",
]


def is_tts_clean(text: str) -> bool:
    return not any(re.search(p, text) for p in TTS_BAD_PATTERNS)


def add_stt_noise(text: str, rng: random.Random) -> str:
    s = text.lower().rstrip("?.!")
    repls = [
        ("lâmpada", "lampada"),
        ("luz", "lus"),
        ("arandelas", "arandela"),
        ("interfone", "interfon"),
        ("escritório", "escritorio"),
        ("ventilador", "ventilado"),
        ("por cento", "porcento"),
        ("está", "ta"),
        ("você", "voce"),
        ("não", "nao"),
    ]
    rng.shuffle(repls)
    for a, b in repls[:2]:
        if a in s and rng.random() < 0.6:
            s = s.replace(a, b, 1)
    return s


def fmt_pt_num(val: float) -> str:
    if float(val).is_integer():
        return str(int(val))
    return f"{val:.1f}".replace(".", ",")


FEMININE_AREAS = {"sala de estar", "cozinha", "varanda", "garagem", "lavanderia", "área gourmet", "suíte", "sala de jantar"}


def area_prep(area: str) -> str:
    al = area.lower()
    return f"da {al}" if al in FEMININE_AREAS else f"do {al}"


def fmt_area_name(pattern: str, area: str) -> str:
    return pattern.replace("do {area_l}", area_prep(area)).replace("da {area_l}", area_prep(area)).format(area_l=area.lower())


def build_virtual_home(rng: random.Random, banks: dict, include_real_home: bool = False) -> list[dict]:
    devices = []
    if include_real_home:
        devices.extend([
            {"name": "Luz do quarto", "aliases": ["Lâmpada do quarto", "Luz", "Lâmpada"], "domain": "light", "area": "Quarto", "state": rng.choice(["on", "off"]), "rgb": True},
            {"name": "Arandelas", "aliases": ["Luz do quintal", "Arandelas do quintal", "Luzes do quintal"], "domain": "light", "area": "Quintal", "state": rng.choice(["on", "off"]), "rgb": False},
            {"name": "TV do Quarto", "aliases": ["TV do quarto", "Televisão do quarto", "TV"], "domain": "switch", "area": "Quarto", "state": rng.choice(["on", "off"])},
            {"name": "Interfone Alertas", "aliases": ["Alertas do interfone", "Interfone"], "domain": "switch", "area": "Sala de estar", "state": rng.choice(["on", "off"])},
        ])
        return devices

    areas = rng.sample(banks["virtual_areas"], k=rng.randint(3, 6))
    used_names = set()

    for area in areas:
        area_l = area.lower()
        # Add 1-2 lights
        for _ in range(rng.randint(1, 2)):
            tpl = rng.choice(banks["device_catalog"]["light"][:6])
            name = fmt_area_name(tpl["name"], area)
            if name in used_names:
                continue
            used_names.add(name)
            aliases = [fmt_area_name(a, area) for a in tpl["aliases"]]
            devices.append({
                "name": name, "aliases": aliases, "domain": "light",
                "area": area, "state": rng.choice(["on", "off"]), "rgb": tpl.get("rgb", False),
            })

    # Add 1-3 other domain devices
    other_domains = ["switch", "media_player", "climate", "cover", "fan", "scene"]
    for dom in rng.sample(other_domains, k=rng.randint(3, 5)):
        area = rng.choice(areas)
        area_l = area.lower()
        tpl = rng.choice(banks["device_catalog"][dom])
        name = fmt_area_name(tpl["name"], area)
        if name in used_names:
            continue
        used_names.add(name)
        aliases = [fmt_area_name(a, area) for a in tpl["aliases"]]
        st = {
            "switch": rng.choice(["on", "off"]),
            "media_player": rng.choice(["playing", "paused", "idle", "off"]),
            "climate": rng.choice(["off", "cool", "auto"]),
            "cover": rng.choice(["open", "closed"]),
            "fan": rng.choice(["on", "off"]),
            "scene": "unknown",
        }[dom]
        devices.append({"name": name, "aliases": aliases, "domain": dom, "area": area, "state": st})

    return devices


def render_static_context(devices: list[dict]) -> str:
    lines = ["Static Context: An overview of the areas and the devices in this smart home:"]
    for d in devices:
        names = ", ".join([d["name"]] + [a for a in d.get("aliases", []) if a != d["name"]])
        lines.append(f"- names: {names}")
        lines.append(f"  domain: {d['domain']}")
        lines.append(f"  areas: {d['area']}")
        lines.append(f"  state: {d['state']}")
    return "\n".join(lines)


def make_system_prompt(rng: random.Random, banks: dict, devices: list[dict], weather_block: str = "") -> str:
    base = rng.choice(banks["system_prompts"])
    parts = [base]
    if weather_block:
        parts.append(weather_block)
    parts.append(render_static_context(devices))
    return "\n\n".join(parts)


def pick_target_label(rng: random.Random, d: dict) -> str:
    opts = [d["name"]] + d.get("aliases", [])
    return rng.choice(opts)


def generate_device_example(rng: random.Random, banks: dict, include_real: bool) -> dict | None:
    devices = build_virtual_home(rng, banks, include_real_home=include_real)
    sys_prompt = make_system_prompt(rng, banks, devices)
    d = rng.choice(devices)
    target = pick_target_label(rng, d)
    dom = d["domain"]

    tool_name = ""
    tool_args = {}
    user_msg = ""
    reply = ""

    if dom == "light":
        action = rng.choices(["on", "off", "brightness", "color", "color_brightness"], weights=[28, 28, 18, 16, 10])[0]
        if action in ("color", "color_brightness") and not d.get("rgb", False):
            action = rng.choice(["on", "off", "brightness"])
        if action == "on":
            tool_name = "HassTurnOn"
            tool_args = {"name": d["name"], "area": d["area"], "domain": ["light"]}
            user_msg = rng.choice(banks["utterances"]["light_on"]).format(target=target)
            reply = rng.choice(banks["tts_replies"]["on"]).format(target=d["name"])
        elif action == "off":
            tool_name = "HassTurnOff"
            tool_args = {"name": d["name"], "area": d["area"], "domain": ["light"]}
            user_msg = rng.choice(banks["utterances"]["light_off"]).format(target=target)
            reply = rng.choice(banks["tts_replies"]["off"]).format(target=d["name"])
        elif action == "brightness":
            pct = rng.choice([10, 15, 20, 25, 30, 40, 50, 60, 70, 75, 80, 90, 100])
            tool_name = "HassLightSet"
            tool_args = {"name": d["name"], "area": d["area"], "brightness": pct}
            user_msg = rng.choice(banks["utterances"]["light_brightness"]).format(target=target, pct=pct)
            reply = rng.choice(banks["tts_replies"]["brightness"]).format(target=d["name"], pct=pct)
        elif action == "color":
            col = rng.choice(banks["colors"])
            tool_name = "HassLightSet"
            tool_args = {"name": d["name"], "area": d["area"], "color": col["en"]}
            user_msg = rng.choice(banks["utterances"]["light_color"]).format(target=target, color_pt=col["pt"])
            reply = rng.choice(banks["tts_replies"]["color"]).format(target=d["name"], color_pt=col["pt"])
        else:
            col = rng.choice(banks["colors"])
            pct = rng.choice([20, 30, 50, 70, 80, 100])
            tool_name = "HassLightSet"
            tool_args = {"name": d["name"], "area": d["area"], "color": col["en"], "brightness": pct}
            user_msg = rng.choice(banks["utterances"]["light_color_brightness"]).format(target=target, color_pt=col["pt"], pct=pct)
            reply = rng.choice(banks["tts_replies"]["color_brightness"]).format(target=d["name"], color_pt=col["pt"], pct=pct)

    elif dom == "switch":
        action = rng.choice(["on", "off"])
        tool_name = "HassTurnOn" if action == "on" else "HassTurnOff"
        tool_args = {"name": d["name"], "area": d["area"], "domain": ["switch"]}
        user_msg = rng.choice(banks["utterances"][f"switch_{action}"]).format(target=target)
        reply = rng.choice(banks["tts_replies"][action]).format(target=d["name"])

    elif dom == "media_player":
        action = rng.choice(["pause", "unpause", "volume", "off", "on"])
        if action == "pause":
            tool_name = "HassMediaPause"
            tool_args = {"name": d["name"], "area": d["area"]}
            user_msg = rng.choice(banks["utterances"]["media_pause"]).format(target=target)
            reply = rng.choice(banks["tts_replies"]["pause"]).format(target=d["name"])
        elif action == "unpause":
            tool_name = "HassMediaUnpause"
            tool_args = {"name": d["name"], "area": d["area"]}
            user_msg = rng.choice(banks["utterances"]["media_unpause"]).format(target=target)
            reply = rng.choice(banks["tts_replies"]["unpause"]).format(target=d["name"])
        elif action == "volume":
            vol = rng.choice([0, 10, 15, 20, 25, 30, 40, 50, 60, 75, 80, 100])
            tool_name = "HassSetVolume"
            tool_args = {"name": d["name"], "area": d["area"], "volume_level": vol}
            user_msg = rng.choice(banks["utterances"]["media_volume"]).format(target=target, vol=vol)
            reply = rng.choice(banks["tts_replies"]["volume"]).format(target=d["name"], vol=vol)
        else:
            tool_name = "HassTurnOn" if action == "on" else "HassTurnOff"
            tool_args = {"name": d["name"], "area": d["area"], "domain": ["media_player"]}
            user_msg = rng.choice(banks["utterances"][f"switch_{action}"]).format(target=target)
            reply = rng.choice(banks["tts_replies"][action]).format(target=d["name"])

    elif dom == "climate":
        action = rng.choices(["temp", "on", "off"], weights=[60, 20, 20])[0]
        if action == "temp":
            temp = rng.randint(18, 26)
            tool_name = "HassClimateSetTemperature"
            tool_args = {"name": d["name"], "area": d["area"], "temperature": temp}
            user_msg = rng.choice(banks["utterances"]["climate_temp"]).format(target=target, temp=temp)
            reply = rng.choice(banks["tts_replies"]["climate"]).format(target=d["name"], temp=temp)
        else:
            tool_name = "HassTurnOn" if action == "on" else "HassTurnOff"
            tool_args = {"name": d["name"], "area": d["area"], "domain": ["climate"]}
            user_msg = rng.choice(banks["utterances"][f"switch_{action}"]).format(target=target)
            reply = rng.choice(banks["tts_replies"][action]).format(target=d["name"])

    elif dom == "cover":
        pos = rng.choice([0, 25, 50, 75, 100])
        tool_name = "HassSetPosition"
        tool_args = {"name": d["name"], "area": d["area"], "position": pos}
        user_msg = rng.choice(banks["utterances"]["cover_pos"]).format(target=target, pos=pos)
        reply = rng.choice(banks["tts_replies"]["cover"]).format(target=d["name"], pos=pos)

    elif dom == "fan":
        action = rng.choices(["speed", "on", "off"], weights=[50, 25, 25])[0]
        if action == "speed":
            pct = rng.choice([25, 33, 50, 66, 75, 100])
            tool_name = "HassFanSetSpeed"
            tool_args = {"name": d["name"], "area": d["area"], "percentage": pct}
            user_msg = rng.choice(banks["utterances"]["fan_speed"]).format(target=target, pct=pct)
            reply = rng.choice(banks["tts_replies"]["fan"]).format(target=d["name"], pct=pct)
        else:
            tool_name = "HassTurnOn" if action == "on" else "HassTurnOff"
            tool_args = {"name": d["name"], "area": d["area"], "domain": ["fan"]}
            user_msg = rng.choice(banks["utterances"][f"switch_{action}"]).format(target=target)
            reply = rng.choice(banks["tts_replies"][action]).format(target=d["name"])

    elif dom == "scene":
        tool_name = "HassTurnOn"
        tool_args = {"name": d["name"], "area": d["area"], "domain": ["scene"]}
        user_msg = rng.choice(banks["utterances"]["scene_on"]).format(target=target)
        reply = rng.choice(banks["tts_replies"]["scene"]).format(target=d["name"])

    if rng.random() < 0.20:
        user_msg = add_stt_noise(user_msg, rng)

    tc_id = f"call_{rng.randint(1000, 9999)}"
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_msg},
        {
            "role": "assistant",
            "tool_calls": [{"id": tc_id, "type": "function", "function": {"name": tool_name, "arguments": tool_args}}],
        },
        {
            "role": "tool",
            "tool_call_id": tc_id,
            "name": tool_name,
            "content": json.dumps({"success": True, "result": "ok"}, ensure_ascii=False),
        },
        {"role": "assistant", "content": reply},
    ]
    return {"category": "device_real" if include_real else "device_virtual", "messages": messages}


def generate_compound_example(rng: random.Random, banks: dict, include_real: bool) -> dict | None:
    devices = build_virtual_home(rng, banks, include_real_home=include_real)
    lights = [d for d in devices if d["domain"] in ("light", "switch")]
    if len(lights) < 2:
        return None
    d1, d2 = rng.sample(lights, 2)
    a1, a2 = rng.choice([("on", "off"), ("off", "on"), ("on", "on"), ("off", "off")])
    v1 = "liga" if a1 == "on" else "desliga"
    v2 = "acende" if (a2 == "on" and d2["domain"] == "light") else ("liga" if a2 == "on" else "apaga")

    t1, t2 = pick_target_label(rng, d1), pick_target_label(rng, d2)
    user_msg = f"{v1.capitalize()} {t1} e {v2} {t2}"
    if rng.random() < 0.25:
        user_msg = add_stt_noise(user_msg, rng)

    tc1_name = "HassTurnOn" if a1 == "on" else "HassTurnOff"
    tc2_name = "HassTurnOn" if a2 == "on" else "HassTurnOff"
    id1, id2 = f"call_{rng.randint(1000, 4999)}", f"call_{rng.randint(5000, 9999)}"

    r1 = "ligada" if a1 == "on" else "desligada"
    r2 = "ligada" if a2 == "on" else "desligada"
    reply = f"Pronto, {d1['name']} {r1} e {d2['name']} {r2}."

    messages = [
        {"role": "system", "content": make_system_prompt(rng, banks, devices)},
        {"role": "user", "content": user_msg},
        {
            "role": "assistant",
            "tool_calls": [
                {"id": id1, "type": "function", "function": {"name": tc1_name, "arguments": {"name": d1["name"], "area": d1["area"], "domain": [d1["domain"]]}}},
                {"id": id2, "type": "function", "function": {"name": tc2_name, "arguments": {"name": d2["name"], "area": d2["area"], "domain": [d2["domain"]]}}},
            ],
        },
        {"role": "tool", "tool_call_id": id1, "name": tc1_name, "content": json.dumps({"success": True})},
        {"role": "tool", "tool_call_id": id2, "name": tc2_name, "content": json.dumps({"success": True})},
        {"role": "assistant", "content": reply},
    ]
    return {"category": "compound", "messages": messages}


def generate_weather_sea_example(rng: random.Random, banks: dict) -> dict:
    devices = build_virtual_home(rng, banks, include_real_home=rng.random() < 0.7)
    cond_hj = rng.choice(["Ensolarado", "Parcialmente nublado", "Nublado", "Chuva fraca", "Pancadas de chuva"])
    cond_am = rng.choice(["Ensolarado", "Parcialmente nublado", "Chuva moderada", "Nublado"])
    max_hj = rng.randint(23, 35)
    min_hj = max_hj - rng.randint(5, 9)
    rain_hj = rng.choice([0, 0.5, 1.4, 3.2, 8.5, 15.0])
    wind_hj = rng.randint(6, 32)

    max_am = rng.randint(22, 34)
    min_am = max_am - rng.randint(5, 9)
    rain_am = rng.choice([0, 0, 2.0, 6.5, 18.0])
    wind_am = rng.randint(6, 34)

    wave_now = round(rng.uniform(0.3, 1.9), 1)
    wind_sea_now = rng.randint(6, 34)
    wave_tom = round(rng.uniform(0.3, 2.0), 1)
    wind_sea_tom = rng.randint(6, 36)

    weather_block = (
        f"Previsão de hoje: {cond_hj}, máxima {max_hj}°C, mínima {min_hj}°C, chuva {fmt_pt_num(rain_hj)}mm, vento {wind_hj} km/h. "
        f"Previsão de amanhã: {cond_am}, máxima {max_am}°C, mínima {min_am}°C, chuva {fmt_pt_num(rain_am)}mm, vento {wind_am} km/h.\n"
        f"Mar na Ponta da Fruta agora: ondas {fmt_pt_num(wave_now)}m, vento {wind_sea_now} km/h. "
        f"Mar amanhã: ondas {fmt_pt_num(wave_tom)}m, vento {wind_sea_tom} km/h. "
        f"Para treino de natação no mar, considere bom com ondas abaixo de 0,8 metro e vento fraco, moderado entre 0,8 e 1,2 metro, e agitado/não recomendado acima de 1,2 metro ou rajadas fortes."
    )
    sys_prompt = make_system_prompt(rng, banks, devices, weather_block=weather_block)

    kind = rng.choice(["weather_today", "weather_tomorrow", "sea_now", "sea_tomorrow"])
    if kind == "weather_today":
        user_msg = rng.choice(["Como está o tempo hoje?", "Qual a previsão do tempo para hoje?", "Vai fazer calor hoje?", "Tem previsão de chuva hoje?"])
        chuva_txt = "sem previsão de chuva" if rain_hj == 0 else f"com previsão de {fmt_pt_num(rain_hj)} milímetros de chuva"
        reply = f"Hoje o tempo fica {cond_hj.lower()}, com mínima de {min_hj} e máxima de {max_hj} graus, {chuva_txt} e vento de {wind_hj} quilômetros por hora."
    elif kind == "weather_tomorrow":
        user_msg = rng.choice(["Como vai estar o tempo amanhã?", "Qual a previsão de amanhã?", "Vai chover amanhã?"])
        chuva_txt = "sem chuva prevista" if rain_am == 0 else f"com {fmt_pt_num(rain_am)} milímetros de chuva"
        reply = f"Amanhã a previsão é de tempo {cond_am.lower()}, variando de {min_am} a {max_am} graus, {chuva_txt} e vento de {wind_am} quilômetros por hora."
    elif kind == "sea_now":
        user_msg = rng.choice(["Como está o mar na Ponta da Fruta?", "Dá pra nadar no mar agora?", "O mar tá bom pra treino hoje?"])
        if wave_now < 0.8 and wind_sea_now < 20:
            verdict = "está bom para treino de natação"
        elif wave_now <= 1.2 and wind_sea_now < 25:
            verdict = "está moderado para nadar"
        else:
            verdict = "está agitado e não recomendado para treino de natação"
        unit = "metro" if wave_now <= 1.0 else "metros"
        reply = f"O mar na Ponta da Fruta {verdict}, com ondas de {fmt_pt_num(wave_now)} {unit} e vento de {wind_sea_now} quilômetros por hora."
    else:
        user_msg = rng.choice(["Como vai estar o mar amanhã?", "Amanhã dá pra nadar na Ponta da Fruta?", "Previsão do mar para amanhã"])
        if wave_tom < 0.8 and wind_sea_tom < 20:
            verdict = "vai estar bom para treino de natação"
        elif wave_tom <= 1.2 and wind_sea_tom < 25:
            verdict = "vai ficar moderado para nadar"
        else:
            verdict = "vai ficar agitado e não recomendado para natação"
        unit = "metro" if wave_tom <= 1.0 else "metros"
        reply = f"Amanhã o mar na Ponta da Fruta {verdict}, com ondas de {fmt_pt_num(wave_tom)} {unit} e vento de {wind_sea_tom} quilômetros por hora."

    return {
        "category": "weather_sea_tts",
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": reply},
        ],
    }


def generate_negative_example(rng: random.Random, banks: dict) -> dict:
    include_real = rng.random() < 0.55
    devices = build_virtual_home(rng, banks, include_real_home=include_real)
    present_domains = {d["domain"] for d in devices}

    # 50% de chance de gerar recusa parametrizada para domínios ausentes (ex.: climate/cover/fan/media_player)
    domain_negatives = []
    if "climate" not in present_domains:
        t = rng.randint(18, 25)
        domain_negatives.extend([
            (f"Coloca o ar-condicionado do quarto em {t} graus", "o ar-condicionado"),
            (f"Ajusta o ar-condicionado da sala para {t} graus", "o ar-condicionado"),
            ("Liga o ar-condicionado do escritório", "o ar-condicionado"),
        ])
    if "cover" not in present_domains:
        p = rng.choice([25, 50, 75, 100])
        domain_negatives.extend([
            ("Abre a persiana do quarto", "a persiana"),
            (f"Coloca a cortina da sala em {p} por cento", "a cortina"),
            ("Fecha a persiana do escritório", "a persiana"),
        ])
    if "fan" not in present_domains:
        p = rng.choice([30, 50, 80])
        domain_negatives.extend([
            (f"Coloca o ventilador da sala em {p} por cento", "o ventilador"),
            ("Liga o ventilador do quarto", "o ventilador"),
        ])

    if domain_negatives and rng.random() < 0.55:
        user_msg, missing = rng.choice(domain_negatives)
    else:
        missing = rng.choice(banks["missing_devices"])
        verb = rng.choice(["Liga", "Desliga", "Abre", "Fecha", "Ativa"])
        user_msg = f"{verb} {missing}"

    reply = rng.choice(banks["tts_replies"]["not_found"]).format(missing=missing)
    return {
        "category": "negative_refusal",
        "messages": [
            {"role": "system", "content": make_system_prompt(rng, banks, devices)},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": reply},
        ],
    }


def generate_datetime_example(rng: random.Random, banks: dict) -> dict:
    devices = build_virtual_home(rng, banks, include_real_home=rng.random() < 0.5)
    user_msg = rng.choice(banks["utterances"]["datetime"])
    h = rng.randint(6, 23)
    m = rng.choice([0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55])
    day = rng.randint(1, 28)
    month = rng.choice(["janeiro", "março", "maio", "julho", "setembro", "dezembro"])
    tc_id = f"call_{rng.randint(1000, 9999)}"
    if "dia" in user_msg.lower() or "data" in user_msg.lower():
        reply = f"Hoje é dia {day} de {month}."
    else:
        reply = f"Agora são {h} horas." if m == 0 else f"Agora são {h} horas e {m} minutos."
    return {
        "category": "datetime",
        "messages": [
            {"role": "system", "content": make_system_prompt(rng, banks, devices)},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "tool_calls": [{"id": tc_id, "type": "function", "function": {"name": "GetDateTime", "arguments": {}}}]},
            {"role": "tool", "tool_call_id": tc_id, "name": "GetDateTime", "content": json.dumps({"time": f"{h:02d}:{m:02d}", "date": f"{day} de {month}"}, ensure_ascii=False)},
            {"role": "assistant", "content": reply},
        ],
    }


def generate_weather_sea_tool_example(rng: random.Random, banks: dict) -> dict:
    """Exemplos com prompt 100% estático chamando intent_script__Consultar{Clima,Mar}*."""
    devices = build_virtual_home(rng, banks, include_real_home=rng.random() < 0.75)
    sys_prompt = make_system_prompt(rng, banks, devices)

    temp_now = rng.randint(20, 32)
    tmin = rng.randint(18, min(24, temp_now))
    tmax = rng.randint(max(temp_now, 26), 36)
    rain = rng.choice([0.0, 0.0, 0.0, 1.5, 4.2, 12.0])
    cond = rng.choice(["ensolarado", "parcialmente nublado", "nublado", "com previsão de chuva"])
    alerta = rng.choice(["nenhum alerta ativo", "nenhum alerta ativo", "hoje: alerta amarelo de chuvas intensas", "hoje: alerta laranja de vendaval"])

    wave = round(rng.uniform(0.3, 1.9), 1)
    wind = rng.randint(6, 32)
    per = rng.randint(6, 13)
    agua = rng.randint(22, 27)
    verdict = "agitado e não recomendado para natação" if (wave > 1.2 or wind >= 25) else ("moderado para natação" if wave > 0.8 else "bom para natação")

    kind = rng.choice(["clima_hoje", "clima_amanha", "mar_hoje", "mar_amanha"])
    tc_id = f"call_{rng.randint(1000, 9999)}"

    if kind == "clima_hoje":
        tool_name = "intent_script__ConsultarClima"
        user_msg = rng.choice([
            "Será que vai fazer calor hoje?",
            "Preciso levar guarda-chuva se eu sair agora?",
            "Como tá o clima aqui fora hoje?",
            "Tem algum alerta meteorológico em Vila Velha hoje?",
            "Qual a temperatura atual e a previsão de hoje?",
            "Vai chover hoje por aqui?",
        ])
        chuva_txt = f"acumulado de {fmt_pt_num(rain)} milímetros de chuva" if rain > 0 else "sem previsão de chuva"
        speech = f"Agora faz {temp_now} graus, {cond}, mínima de {tmin} e máxima de {tmax} graus, {chuva_txt}."
        if alerta != "nenhum alerta ativo":
            speech += f" Atenção: {alerta}."
        reply = speech
    elif kind == "clima_amanha":
        tool_name = "intent_script__ConsultarClimaAmanha"
        user_msg = rng.choice([
            "Como vai ficar o tempo amanhã?",
            "Será que vai chover amanhã cedo?",
            "Qual a previsão do tempo para amanhã?",
            "Amanhã vai fazer muito calor?",
            "Qual a máxima e a mínima previstas para amanhã?",
        ])
        chuva_txt = f"acumulado de {fmt_pt_num(rain)} milímetros de chuva" if rain > 0 else "sem previsão de chuva"
        speech = f"Para amanhã, a previsão é de tempo {cond}, mínima de {tmin} e máxima de {tmax} graus, {chuva_txt}."
        reply = speech
    elif kind == "mar_hoje":
        tool_name = "intent_script__ConsultarMar"
        user_msg = rng.choice([
            "Será que vale a pena ir nadar na Ponta da Fruta agora?",
            "Como estão as condições do mar hoje para natação?",
            "O mar na Ponta da Fruta está calmo ou agitado agora?",
            "Qual a altura das ondas e o vento na praia hoje?",
            "Dá pra fazer um treino de natação no mar hoje?",
        ])
        speech = f"Na Ponta da Fruta, o mar agora está {verdict}, ondas de {fmt_pt_num(wave)} metros com período de {per} segundos, água a {agua} graus e vento de {wind} quilômetros por hora."
        reply = speech
    else:
        tool_name = "intent_script__ConsultarMarAmanha"
        user_msg = rng.choice([
            "Amanhã o mar vai estar bom para natação?",
            "Como vão ficar as ondas na Ponta da Fruta amanhã?",
            "Qual a previsão de mar e vento para amanhã?",
            "Será que dá para nadar na praia amanhã cedo?",
        ])
        speech = f"Para amanhã na Ponta da Fruta, a previsão é de ondas de até {fmt_pt_num(wave)} metros e vento de até {wind} quilômetros por hora."
        reply = speech

    if rng.random() < 0.2:
        user_msg = add_stt_noise(user_msg, rng)

    return {
        "category": "weather_sea_tool",
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "tool_calls": [{"id": tc_id, "type": "function", "function": {"name": tool_name, "arguments": {}}}]},
            {"role": "tool", "tool_call_id": tc_id, "name": tool_name, "content": json.dumps({"speech": {"plain": {"speech": speech}}}, ensure_ascii=False)},
            {"role": "assistant", "content": reply},
        ],
    }


CLOUD_QA_BANK = [
    ("o que é computação quântica", "A computação quântica usa qubits que podem representar zero e um ao mesmo tempo. Isso permite resolver certos cálculos complexos muito mais rápido do que computadores comuns."),
    ("como funcionam os buracos negros", "Buracos negros são regiões do espaço com gravidade tão intensa que nem a luz consegue escapar. Eles costumam se formar quando estrelas muito massivas entram em colapso."),
    ("qual a diferença entre TCP e UDP", "O TCP garante que todos os pacotes cheguem em ordem e sem perdas, sendo ideal para páginas web. Já o UDP prioriza velocidade sem confirmação de entrega, muito usado em chamadas de voz e jogos."),
    ("como funciona a fotossíntese", "Na fotossíntese, as plantas usam luz solar, água e gás carbônico para produzir glicose e liberar oxigênio. Esse processo ocorre principalmente nos cloroplastos das folhas."),
    ("o que é a teoria da relatividade geral", "A relatividade geral de Einstein explica a gravidade como a curvatura do espaço e do tempo causada pela massa e pela energia. Ela prevê fenômenos como buracos negros e ondas gravitacionais."),
    ("como funcionam as vacinas de RNA mensageiro", "Vacinas de RNA mensageiro entregam instruções temporárias para as células produzirem uma proteína inofensiva do vírus. Com isso, o sistema imunológico aprende a se defender sem precisar do vírus inteiro."),
    ("o que causa a aurora boreal", "A aurora boreal surge quando partículas carregadas do vento solar colidem com gases da alta atmosfera perto dos polos magnéticos da Terra. Essas colisões liberam luz colorida no céu noturno."),
    ("como funciona o protocolo DNS", "O DNS traduz nomes de sites fáceis de lembrar em endereços numéricos que os servidores entendem. Sem ele, seria preciso digitar números de IP para acessar cada página na internet."),
    ("por que o céu é azul", "A luz do sol se espalha ao atravessar a atmosfera da Terra, e os comprimentos de onda azuis se espalham muito mais do que os vermelhos. Por isso enxergamos o céu azul durante o dia."),
    ("como funciona a energia geotérmica", "A energia geotérmica aproveita o calor natural armazenado no interior da Terra para aquecer água e gerar vapor. Esse vapor movimenta turbinas que produzem eletricidade de forma contínua."),
    ("o que é um banco de dados vetorial", "Um banco de dados vetorial armazena representações numéricas de textos ou imagens para buscar itens por similaridade de significado. Ele é muito usado em sistemas de inteligência artificial e busca semântica."),
    ("como funciona a criptografia de ponta a ponta", "Na criptografia de ponta a ponta, a mensagem é embaralhada no aparelho de quem envia e só pode ser decifrada no aparelho de quem recebe. Nem o servidor intermediário consegue ler o conteúdo."),
    ("o que é efeito estufa", "O efeito estufa é o processo natural em que gases da atmosfera retêm parte do calor do sol, mantendo o planeta aquecido. O excesso desses gases intensifica o aquecimento global."),
    ("como funciona um motor elétrico", "Um motor elétrico converte energia elétrica em movimento usando a interação entre campos magnéticos e correntes elétricas. Essa força faz o rotor girar de forma silenciosa e eficiente."),
    ("o que são exoplanetas", "Exoplanetas são planetas que orbitam estrelas fora do nosso Sistema Solar. Astrônomos já descobriram milhares deles observando pequenas quedas no brilho das estrelas."),
    ("como funciona o Wi-Fi", "O Wi-Fi transmite dados sem fio por meio de ondas de rádio entre o roteador e os dispositivos conectados. Ele opera principalmente nas faixas de dois vírgula quatro e cinco gigahertz."),
]


def generate_cloud_delegation_example(rng: random.Random, banks: dict) -> dict:
    """Exemplos de delegação explícita para script__consultar_ia_nuvem (Gemini)."""
    devices = build_virtual_home(rng, banks, include_real_home=rng.random() < 0.7)
    sys_prompt = make_system_prompt(rng, banks, devices)
    topic, answer = rng.choice(CLOUD_QA_BANK)
    prefix = rng.choice([
        "Pesquisa na nuvem",
        "Consulta no Gemini",
        "Pergunta pro Gemini",
        "Pesquise na nuvem para mim",
        "Usa o Gemini para explicar",
        "Consulta na nuvem e me explica",
    ])
    user_msg = f"{prefix} {topic}"
    if rng.random() < 0.15:
        user_msg = add_stt_noise(user_msg, rng)
    tc_id = f"call_{rng.randint(1000, 9999)}"
    pergunta_arg = f"Explique {topic}" if not topic.startswith(("o que", "como", "qual", "por que")) else topic.capitalize()

    return {
        "category": "cloud_delegation",
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_msg},
            {
                "role": "assistant",
                "tool_calls": [{"id": tc_id, "type": "function", "function": {"name": "script__consultar_ia_nuvem", "arguments": {"pergunta": pergunta_arg}}}],
            },
            {
                "role": "tool",
                "tool_call_id": tc_id,
                "name": "script__consultar_ia_nuvem",
                "content": json.dumps({"result": {"resposta": answer}}, ensure_ascii=False),
            },
            {"role": "assistant", "content": answer},
        ],
    }


def generate_qa_example(rng: random.Random, banks: dict, qa_item: dict) -> dict:
    devices = build_virtual_home(rng, banks, include_real_home=rng.random() < 0.3)
    return {
        "category": "general_qa_ptbr",
        "messages": [
            {"role": "system", "content": make_system_prompt(rng, banks, devices)},
            {"role": "user", "content": qa_item["u"]},
            {"role": "assistant", "content": qa_item["a"]},
        ],
    }


def validate_example(ex: dict, rendered: str, eval_users: set[str]) -> tuple[bool, str]:
    msgs = ex["messages"]
    user_txt = next(m["content"] for m in msgs if m["role"] == "user").strip().lower()
    if user_txt in eval_users:
        return False, "eval_leakage"

    if "<|channel>thought" in rendered or "<|think|>" in rendered:
        return False, "thinking_token_present"

    for m in msgs:
        if m["role"] == "assistant":
            if m.get("content") and not is_tts_clean(m["content"]):
                return False, f"tts_dirty:{m['content']}"
            for tc in m.get("tool_calls") or []:
                fn = tc["function"]
                if fn["name"] in ("HassTurnOn", "HassTurnOff"):
                    args = fn.get("arguments") or {}
                    if "light" in (args.get("domain") or []) and "device_class" in args:
                        return False, "device_class_on_light"

    if "<|turn>model\n" not in rendered or not rendered.endswith("<turn|>\n"):
        return False, "template_boundary_invalid"
    return True, "ok"


def load_distilled_examples(path: Path = DISTILLED_PATH) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("messages"):
            out.append({
                "category": row.get("category", "distilled"),
                "messages": row["messages"],
                "source": "distilled",
            })
    return out


def load_all_eval_users() -> set[str]:
    users = set()
    for p in (EVAL_PATH, EVAL_V2_PATH, EVAL_V3_PATH):
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("user"):
                users.add(row["user"].strip().lower())
            for m in row.get("messages") or []:
                if m.get("role") == "user" and m.get("content"):
                    users.add(m["content"].strip().lower())
    return users


def main():
    parser = argparse.ArgumentParser(description="Build Gemma 4 E2B HA PT-BR dataset")
    parser.add_argument("--distilled-path", type=Path, default=DISTILLED_PATH)
    parser.add_argument("--no-distilled", action="store_true", help="Ignora data/distilled_ha_ptbr.jsonl")
    args = parser.parse_args()

    rng = random.Random(42)
    banks = json.loads(BANKS_PATH.read_text(encoding="utf-8"))
    tools = json.loads(TOOLS_PATH.read_text(encoding="utf-8"))
    eval_users = load_all_eval_users()

    env = Environment(trim_blocks=False, lstrip_blocks=False)
    template = env.from_string(TEMPLATE_PATH.read_text(encoding="utf-8"))

    raw_examples = []
    # 1) ~1,150 single device controls (20% real home, 80% virtual homes)
    for i in range(1250):
        ex = generate_device_example(rng, banks, include_real=(i < 250))
        if ex:
            raw_examples.append(ex)

    # 2) ~200 compound multi-tool commands
    for i in range(220):
        ex = generate_compound_example(rng, banks, include_real=(i < 45))
        if ex:
            raw_examples.append(ex)

    # 3) ~120 inline weather + Ponta da Fruta sea/swim TTS examples + ~240 static-prompt tool examples
    for _ in range(120):
        raw_examples.append(generate_weather_sea_example(rng, banks))
    for _ in range(240):
        raw_examples.append(generate_weather_sea_tool_example(rng, banks))

    # 4) ~100 datetime examples
    for _ in range(100):
        raw_examples.append(generate_datetime_example(rng, banks))

    # 5) ~260 negative refusal examples (including missing climate/cover/fan domains)
    for _ in range(260):
        raw_examples.append(generate_negative_example(rng, banks))

    # 6) ~120 explicit cloud delegation examples (script__consultar_ia_nuvem)
    for _ in range(120):
        raw_examples.append(generate_cloud_delegation_example(rng, banks))

    # 7) ~180 general pt-BR QA anchor examples (varied home prompts, sem chamar nuvem)
    qa_pool = banks["general_qa_ptbr"]
    for i in range(180):
        raw_examples.append(generate_qa_example(rng, banks, qa_pool[i % len(qa_pool)]))

    # 8) Exemplos destilados via NanoGPT (padrão + hard, formato neutro, quando disponíveis)
    distilled_loaded = []
    if not args.no_distilled:
        distilled_loaded.extend(load_distilled_examples(args.distilled_path))
        if DISTILLED_HARD_PATH.exists():
            distilled_loaded.extend(load_distilled_examples(DISTILLED_HARD_PATH))
    raw_examples.extend(distilled_loaded)
    raw_examples = [sanitize_light_args(ex) for ex in raw_examples]

    validated = []
    rejected = {}
    seen_hashes = set()
    source_counts = {"programmatic": 0, "distilled": 0}

    for ex in raw_examples:
        rendered = template.render(
            messages=ex["messages"],
            tools=tools,
            bos_token="<bos>",
            enable_thinking=False,
            preserve_thinking=False,
            add_generation_prompt=False,
        )
        ok, reason = validate_example(ex, rendered, eval_users)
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

    train_path = BASE_DIR / "data" / "train_ha_ptbr.jsonl"
    val_path = BASE_DIR / "data" / "val_ha_ptbr.jsonl"
    imatrix_path = BASE_DIR / "data" / "imatrix_calib_ptbr.txt"

    with train_path.open("w", encoding="utf-8") as f:
        for row in train_set:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with val_path.open("w", encoding="utf-8") as f:
        for row in val_set:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Save 150 diverse prompts for llama-imatrix calibration
    with imatrix_path.open("w", encoding="utf-8") as f:
        for row in train_set[:150]:
            f.write(row["text"] + "\n")

    cat_counts = {}
    for row in validated:
        cat_counts[row["category"]] = cat_counts.get(row["category"], 0) + 1

    print(f"Total validated unique examples: {len(validated)} (programmatic={source_counts['programmatic']}, distilled={source_counts['distilled']})")
    print(f"  Train: {len(train_set)} -> {train_path}")
    print(f"  Val:   {len(val_set)} -> {val_path}")
    print(f"  Imatrix calib: 150 -> {imatrix_path}")
    print(f"  By category: {json.dumps(cat_counts, ensure_ascii=False)}")
    if rejected:
        print(f"  Rejected: {rejected}")


if __name__ == "__main__":
    main()
