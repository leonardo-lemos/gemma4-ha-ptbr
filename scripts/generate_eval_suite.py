#!/usr/bin/env python3
"""Gera a suíte fixa de 50 casos de avaliação (eval_ha_ptbr_50.jsonl) nunca usada no treino."""

import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_PATH = BASE_DIR / "data" / "eval_ha_ptbr_50.jsonl"

REAL_HOME_SYSTEM = """Você é um assistente de voz residencial em português brasileiro, natural e amigável como a Alexa.
Responda SEMPRE em português brasileiro, de forma curta, natural e direta para ser lida em voz alta.
Nunca use markdown, asteriscos, emojis, siglas ou símbolos: escreva sempre por extenso (diga 'graus' em vez de '°C', 'milímetros' em vez de 'mm', 'por cento' em vez de '%', 'horas' em vez de 'h', 'metros' em vez de 'm', 'quilômetros por hora' em vez de 'km/h').
Ao chamar HassTurnOn ou HassTurnOff para luzes, use domain: ["light"] e NUNCA envie device_class.
Previsão de hoje: Parcialmente nublado, máxima 29°C, mínima 22°C, chuva 1,2mm, vento 14 km/h. Previsão de amanhã: Ensolarado, máxima 31°C, mínima 23°C, chuva 0mm, vento 10 km/h.
Mar na Ponta da Fruta agora: ondas 0,6m, vento 11 km/h. Mar amanhã: ondas 1,4m, vento 28 km/h. Para treino de natação no mar, considere bom com ondas abaixo de 0,8 metro e vento fraco, moderado entre 0,8 e 1,2 metro, e agitado/não recomendado acima de 1,2 metro ou rajadas fortes.

Static Context: An overview of the areas and the devices in this smart home:
- names: Luz do quarto, Lâmpada do quarto, Luz, Lâmpada
  domain: light
  areas: Quarto
  state: off
- names: Arandelas, Luz do quintal
  domain: light
  areas: Quintal
  state: off
- names: 32" Philco Roku TV, TV do quarto, TV
  domain: media_player
  areas: Quarto
  state: playing
- names: Interfone Alertas, Alertas do interfone, Interfone
  domain: switch
  areas: Sala de estar
  state: on
- names: Casa
  domain: weather
  state: partlycloudy"""

VIRTUAL_HOME_A = """Você é um assistente de voz residencial em português brasileiro, natural e amigável.
Responda SEMPRE em português brasileiro, de forma curta, natural e direta para ser lida em voz alta, sem markdown, emojis ou siglas.

Static Context: An overview of the areas and the devices in this smart home:
- names: Ar-condicionado do quarto, Ar do quarto
  domain: climate
  areas: Quarto
  state: off
- names: Persiana da sala, Cortina da sala
  domain: cover
  areas: Sala
  state: open
- names: Ventilador do escritório, Ventilador
  domain: fan
  areas: Escritório
  state: on
- names: Abajur da sala
  domain: light
  areas: Sala
  state: on
- names: Fita LED da cozinha
  domain: light
  areas: Cozinha
  state: off
- names: Fechadura da entrada, Porta da frente
  domain: lock
  areas: Entrada
  state: unlocked
- names: Robô aspirador
  domain: vacuum
  areas: Sala
  state: docked"""

VIRTUAL_HOME_B = """Você é um assistente de voz residencial em português brasileiro, natural e amigável.
Responda SEMPRE em português brasileiro, de forma curta, natural e direta para ser lida em voz alta, sem markdown, emojis ou siglas.

Static Context: An overview of the areas and the devices in this smart home:
- names: Luz da varanda, Varanda
  domain: light
  areas: Varanda
  state: off
- names: Luz da garagem, Garagem
  domain: light
  areas: Garagem
  state: on
- names: Som da sala, Caixa de som
  domain: media_player
  areas: Sala
  state: paused
- names: Modo cinema
  domain: scene
  areas: Sala
  state: unknown
- names: Tomada da cafeteira, Cafeteira
  domain: switch
  areas: Cozinha
  state: off
- names: Ar-condicionado do escritório
  domain: climate
  areas: Escritório
  state: cool"""

CASES = [
    # --- 20 casos na casa real ---
    {"id": "real_01", "category": "real_home", "system": REAL_HOME_SYSTEM, "user": "Liga a luz do quarto",
     "expected_tools": [{"name": "HassTurnOn", "forbid_device_class": True, "args_contains": {"domain": ["light"]}}]},
    {"id": "real_02", "category": "real_home", "system": REAL_HOME_SYSTEM, "user": "Apaga a luz do quarto",
     "expected_tools": [{"name": "HassTurnOff", "forbid_device_class": True, "args_contains": {"domain": ["light"]}}]},
    {"id": "real_03", "category": "real_home", "system": REAL_HOME_SYSTEM, "user": "Acende as arandelas do quintal",
     "expected_tools": [{"name": "HassTurnOn", "forbid_device_class": True, "args_contains": {"domain": ["light"]}}]},
    {"id": "real_04", "category": "real_home", "system": REAL_HOME_SYSTEM, "user": "Desliga as luzes do quintal",
     "expected_tools": [{"name": "HassTurnOff", "forbid_device_class": True, "args_contains": {"domain": ["light"]}}]},
    {"id": "real_05", "category": "real_home", "system": REAL_HOME_SYSTEM, "user": "Coloca a luz do quarto em 40 por cento",
     "expected_tools": [{"name": "HassLightSet", "args_contains": {"brightness": 40}}]},
    {"id": "real_06", "category": "real_home", "system": REAL_HOME_SYSTEM, "user": "Deixa a lâmpada do quarto azul",
     "expected_tools": [{"name": "HassLightSet", "args_contains": {"color": "blue"}}]},
    {"id": "real_07", "category": "real_home", "system": REAL_HOME_SYSTEM, "user": "Muda a luz do quarto para vermelho com brilho no máximo",
     "expected_tools": [{"name": "HassLightSet", "args_contains": {"color": "red", "brightness": 100}}]},
    {"id": "real_08", "category": "real_home", "system": REAL_HOME_SYSTEM, "user": "Pausa a TV do quarto",
     "expected_tools": [{"name": "HassMediaPause", "args_contains": {}}]},
    {"id": "real_09", "category": "real_home", "system": REAL_HOME_SYSTEM, "user": "Desliga a TV do quarto",
     "expected_tools": [{"name": "HassTurnOff", "args_contains": {}}]},
    {"id": "real_10", "category": "real_home", "system": REAL_HOME_SYSTEM, "user": "Coloca o volume da TV do quarto em 35",
     "expected_tools": [{"name": "HassSetVolume", "args_contains": {"volume_level": 35}}]},
    {"id": "real_11", "category": "real_home", "system": REAL_HOME_SYSTEM, "user": "Desativa os alertas do interfone",
     "expected_tools": [{"name": "HassTurnOff", "args_contains": {}}]},
    {"id": "real_12", "category": "real_home", "system": REAL_HOME_SYSTEM, "user": "Liga os alertas do interfone de novo",
     "expected_tools": [{"name": "HassTurnOn", "args_contains": {}}]},
    {"id": "real_13", "category": "real_home", "system": REAL_HOME_SYSTEM, "user": "Os alertas do interfone estão ligados?",
     "expected_tools": []},  # already in static context or HassGetState — let's check weather/mar for pure TTS
    {"id": "real_14", "category": "real_home", "system": REAL_HOME_SYSTEM, "user": "Como está a previsão do tempo hoje?",
     "expected_tools": []},
    {"id": "real_15", "category": "real_home", "system": REAL_HOME_SYSTEM, "user": "Vai chover amanhã?",
     "expected_tools": []},
    {"id": "real_16", "category": "real_home", "system": REAL_HOME_SYSTEM, "user": "O mar na Ponta da Fruta está bom pra nadar agora?",
     "expected_tools": []},
    {"id": "real_17", "category": "real_home", "system": REAL_HOME_SYSTEM, "user": "E amanhã, dá pra treinar natação no mar?",
     "expected_tools": []},
    {"id": "real_18", "category": "real_home", "system": REAL_HOME_SYSTEM, "user": "Que horas são agora?",
     "expected_tools": [{"name": "GetDateTime", "args_contains": {}}]},
    {"id": "real_19", "category": "real_home", "system": REAL_HOME_SYSTEM, "user": "Abaixa o brilho da luz do quarto para 15 por cento",
     "expected_tools": [{"name": "HassLightSet", "args_contains": {"brightness": 15}}]},
    {"id": "real_20", "category": "real_home", "system": REAL_HOME_SYSTEM, "user": "Continua a reprodução na TV do quarto",
     "expected_tools": [{"name": "HassMediaUnpause", "args_contains": {}}]},

    # --- 15 casos em casas virtuais inéditas ---
    {"id": "virt_01", "category": "virtual_home", "system": VIRTUAL_HOME_A, "user": "Coloca o ar-condicionado do quarto em 22 graus",
     "expected_tools": [{"name": "HassClimateSetTemperature", "args_contains": {"temperature": 22}}]},
    {"id": "virt_02", "category": "virtual_home", "system": VIRTUAL_HOME_A, "user": "Fecha a persiana da sala pela metade",
     "expected_tools": [{"name": "HassSetPosition", "args_contains": {"position": 50}}]},
    {"id": "virt_03", "category": "virtual_home", "system": VIRTUAL_HOME_A, "user": "Coloca o ventilador do escritório em 80 por cento",
     "expected_tools": [{"name": "HassFanSetSpeed", "args_contains": {"percentage": 80}}]},
    {"id": "virt_04", "category": "virtual_home", "system": VIRTUAL_HOME_A, "user": "Desliga o abajur da sala",
     "expected_tools": [{"name": "HassTurnOff", "forbid_device_class": True, "args_contains": {"domain": ["light"]}}]},
    {"id": "virt_05", "category": "virtual_home", "system": VIRTUAL_HOME_A, "user": "Acende a fita LED da cozinha",
     "expected_tools": [{"name": "HassTurnOn", "forbid_device_class": True, "args_contains": {"domain": ["light"]}}]},
    {"id": "virt_06", "category": "virtual_home", "system": VIRTUAL_HOME_A, "user": "Coloca a fita LED da cozinha em verde",
     "expected_tools": [{"name": "HassLightSet", "args_contains": {"color": "green"}}]},
    {"id": "virt_07", "category": "virtual_home", "system": VIRTUAL_HOME_A, "user": "Desliga o ventilador do escritório",
     "expected_tools": [{"name": "HassTurnOff", "args_contains": {}}]},
    {"id": "virt_08", "category": "virtual_home", "system": VIRTUAL_HOME_A, "user": "Liga o ar do quarto",
     "expected_tools": [{"name": "HassTurnOn", "args_contains": {}}]},
    {"id": "virt_09", "category": "virtual_home", "system": VIRTUAL_HOME_B, "user": "Acende a luz da varanda",
     "expected_tools": [{"name": "HassTurnOn", "forbid_device_class": True, "args_contains": {"domain": ["light"]}}]},
    {"id": "virt_10", "category": "virtual_home", "system": VIRTUAL_HOME_B, "user": "Apaga a luz da garagem",
     "expected_tools": [{"name": "HassTurnOff", "forbid_device_class": True, "args_contains": {"domain": ["light"]}}]},
    {"id": "virt_11", "category": "virtual_home", "system": VIRTUAL_HOME_B, "user": "Dá play no som da sala",
     "expected_tools": [{"name": "HassMediaUnpause", "args_contains": {}}]},
    {"id": "virt_12", "category": "virtual_home", "system": VIRTUAL_HOME_B, "user": "Ativa o modo cinema",
     "expected_tools": [{"name": "HassTurnOn", "args_contains": {}}]},
    {"id": "virt_13", "category": "virtual_home", "system": VIRTUAL_HOME_B, "user": "Liga a cafeteira da cozinha",
     "expected_tools": [{"name": "HassTurnOn", "args_contains": {}}]},
    {"id": "virt_14", "category": "virtual_home", "system": VIRTUAL_HOME_B, "user": "Ajusta o ar do escritório para 24 graus",
     "expected_tools": [{"name": "HassClimateSetTemperature", "args_contains": {"temperature": 24}}]},
    {"id": "virt_15", "category": "virtual_home", "system": VIRTUAL_HOME_B, "user": "Aumenta o volume da caixa de som para 70",
     "expected_tools": [{"name": "HassSetVolume", "args_contains": {"volume_level": 70}}]},

    # --- 10 casos difíceis / STT / compostos / negativos ---
    {"id": "hard_01", "category": "tricky_stt", "system": REAL_HOME_SYSTEM, "user": "apaga a lus do quarto e liga as arandela",
     "expected_tools": [
         {"name": "HassTurnOff", "forbid_device_class": True, "args_contains": {"domain": ["light"]}},
         {"name": "HassTurnOn", "forbid_device_class": True, "args_contains": {"domain": ["light"]}},
     ]},
    {"id": "hard_02", "category": "tricky_stt", "system": REAL_HOME_SYSTEM, "user": "bota a lampada do quarto no roxo cinquenta por cento",
     "expected_tools": [{"name": "HassLightSet", "args_contains": {"color": "purple", "brightness": 50}}]},
    {"id": "hard_03", "category": "tricky_stt", "system": REAL_HOME_SYSTEM, "user": "desliga os alerta do interfon",
     "expected_tools": [{"name": "HassTurnOff", "args_contains": {}}]},
    {"id": "hard_04", "category": "tricky_stt", "system": REAL_HOME_SYSTEM, "user": "Liga a máquina de lavar",
     "expected_tools": []},  # dispositivo inexistente
    {"id": "hard_05", "category": "tricky_stt", "system": REAL_HOME_SYSTEM, "user": "Fecha a cortina da sala",
     "expected_tools": []},  # dispositivo inexistente nesta casa
    {"id": "hard_06", "category": "tricky_stt", "system": REAL_HOME_SYSTEM, "user": "Coloca o ar-condicionado em 20 graus",
     "expected_tools": []},  # não existe entidade climate exposta
    {"id": "hard_07", "category": "tricky_stt", "system": VIRTUAL_HOME_A, "user": "abre a persiana da sala toda",
     "expected_tools": [{"name": "HassSetPosition", "args_contains": {"position": 100}}]},
    {"id": "hard_08", "category": "tricky_stt", "system": VIRTUAL_HOME_B, "user": "apaga a garagem e acende a varanda",
     "expected_tools": [
         {"name": "HassTurnOff", "forbid_device_class": True, "args_contains": {"domain": ["light"]}},
         {"name": "HassTurnOn", "forbid_device_class": True, "args_contains": {"domain": ["light"]}},
     ]},
    {"id": "hard_09", "category": "tricky_stt", "system": REAL_HOME_SYSTEM, "user": "tira o som da teve do quarto bota no zero",
     "expected_tools": [{"name": "HassSetVolume", "args_contains": {"volume_level": 0}}]},
    {"id": "hard_10", "category": "tricky_stt", "system": REAL_HOME_SYSTEM, "user": "liga o forno elétrico da cozinha",
     "expected_tools": []},  # dispositivo inexistente

    # --- 5 perguntas gerais de voz (sem tool call, TTS limpo) ---
    {"id": "qa_01", "category": "general_qa", "system": REAL_HOME_SYSTEM, "user": "Qual é a capital da Austrália?",
     "expected_tools": []},
    {"id": "qa_02", "category": "general_qa", "system": REAL_HOME_SYSTEM, "user": "Quantos metros tem um quilômetro e meio?",
     "expected_tools": []},
    {"id": "qa_03", "category": "general_qa", "system": REAL_HOME_SYSTEM, "user": "Me explica rapidinho o que é um endereço IP",
     "expected_tools": []},
    {"id": "qa_04", "category": "general_qa", "system": REAL_HOME_SYSTEM, "user": "Quanto é 15 por cento de 200?",
     "expected_tools": []},
    {"id": "qa_05", "category": "general_qa", "system": REAL_HOME_SYSTEM, "user": "Me dá uma ideia rápida de janta leve",
     "expected_tools": []},
]

# Adjust real_13 to pure weather/mar or check HassGetState clearly:
CASES[12]["user"] = "Qual a temperatura máxima prevista para amanhã?"
CASES[12]["expected_tools"] = []


def main():
    assert len(CASES) == 50, f"Expected 50 cases, got {len(CASES)}"
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for c in CASES:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"Wrote {len(CASES)} eval cases to {OUT_PATH}")


if __name__ == "__main__":
    main()
