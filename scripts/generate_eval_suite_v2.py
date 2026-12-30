#!/usr/bin/env python3
"""
Gera a suíte v2 de 100 casos de avaliação (eval_ha_ptbr_v2_100.jsonl).
Cobre 7 dimensões críticas de produção para Home Assistant Assist em pt-BR:
  1. real_home_strict (20)    — casa real com checagem estrita de name/area/domain e contagem exata
  2. virtual_home_strict (15) — casas inéditas (A, B, C) com checagem estrita de entidade/área
  3. multi_action_stt (15)    — comandos compostos (2-3 tools) + STT brasileiro bem ruidoso
  4. when2call_negatives (15) — negações, dispositivos inexistentes, consultas de estado e rota nuvem
  5. multi_turn_followup (10) — conversas de 2-3 turnos com anáfora ("ela", "lá", "mais baixo")
  6. tool_grounding_tts (15)  — resumo falado pós-tool_response (grounding numérico + TTS limpo + concisão)
  7. general_qa_factual (10)  — perguntas rápidas de voz com checagem factual + TTS limpo + concisão

Os casos são agrupados por system prompt para aproveitar o KV cache estático do llama-server.
"""

import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_PATH = BASE_DIR / "data" / "eval_ha_ptbr_v2_100.jsonl"

REAL_HOME_SYSTEM = """Você é um assistente de voz residencial em português brasileiro, natural e objetivo como a Alexa.
Responda de forma curta e direta para leitura em voz alta, sem markdown, emojis ou siglas (diga graus, metros, milímetros, por cento, quilômetros por hora).
Para perguntas sobre clima, previsão do tempo, chuva, alertas do INMET ou condições do mar e natação na Ponta da Fruta, consulte as ferramentas de clima e mar ou o contexto ao vivo antes de responder.
Se o usuário pedir explicitamente para pesquisar na nuvem ou consultar o Gemini, chame script__consultar_ia_nuvem.

Static Context: An overview of the areas and the devices in this smart home:
- names: Luz do quarto, Lâmpada do quarto, Luz, Lâmpada
  domain: light
  areas: Quarto
- names: Arandelas, Luz do quintal, Arandelas do quintal, Luzes do quintal
  domain: light
  areas: Quintal
- names: TV do Quarto, TV do quarto, Televisão do quarto, TV
  domain: switch
  areas: Quarto
- names: Interfone Alertas, Alertas do interfone, Interfone
  domain: switch
  areas: Sala de estar
- names: Casa, Clima da casa, Tempo agora
  domain: weather
- names: Previsão do tempo hoje, Previsão do tempo, Previsão de hoje
  domain: sensor
- names: Mar Ponta da Fruta, Mar da Ponta da Fruta, Condições do mar, Praia
  domain: sensor
- names: Alertas INMET Vila Velha, Alertas do INMET, Alertas meteorológicos
  domain: sensor"""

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

VIRTUAL_HOME_C = """Você é um assistente de voz residencial em português brasileiro, natural e objetivo.
Responda SEMPRE em português brasileiro, de forma curta e direta para leitura em voz alta, sem markdown, emojis ou siglas.

Static Context: An overview of the areas and the devices in this smart home:
- names: Spot do banheiro, Luz do banheiro
  domain: light
  areas: Banheiro
  state: off
- names: Luminária da bancada, Luz da cozinha
  domain: light
  areas: Cozinha
  state: on
- names: Cortina do quarto, Blackout do quarto
  domain: cover
  areas: Quarto
  state: closed
- names: TV da sala, Televisão da sala
  domain: media_player
  areas: Sala
  state: playing
- names: Bomba da piscina, Piscina
  domain: switch
  areas: Área externa
  state: off
- names: Ar da suíte, Ar-condicionado da suíte
  domain: climate
  areas: Suíte
  state: cool"""


def tool_turn(call_id: str, name: str, arguments: dict, response_obj: dict) -> list[dict]:
    return [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": call_id,
            "name": name,
            "content": json.dumps(response_obj, ensure_ascii=False),
        },
    ]


CASES = [
    # =========================================================================
    # 1. REAL_HOME_STRICT (20 casos) — exige name/area/domain exatos + strict_count
    # =========================================================================
    {"id": "rs_01", "category": "real_home_strict", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "Liga a luz do quarto",
     "expected_tools": [{"name": "HassTurnOn", "forbid_device_class": True,
                         "args_contains": {"domain": ["light"]},
                         "args_any_of": {"name": ["Luz do quarto", "Lâmpada do quarto"], "area": ["Quarto"]}}]},
    {"id": "rs_02", "category": "real_home_strict", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "Apaga a luz do quarto",
     "expected_tools": [{"name": "HassTurnOff", "forbid_device_class": True,
                         "args_contains": {"domain": ["light"]},
                         "args_any_of": {"name": ["Luz do quarto", "Lâmpada do quarto"], "area": ["Quarto"]}}]},
    {"id": "rs_03", "category": "real_home_strict", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "Acende as arandelas do quintal",
     "expected_tools": [{"name": "HassTurnOn", "forbid_device_class": True,
                         "args_contains": {"domain": ["light"]},
                         "args_any_of": {"name": ["Arandelas", "Luz do quintal"], "area": ["Quintal"]}}]},
    {"id": "rs_04", "category": "real_home_strict", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "Desliga as luzes do quintal",
     "expected_tools": [{"name": "HassTurnOff", "forbid_device_class": True,
                         "args_contains": {"domain": ["light"]},
                         "args_any_of": {"name": ["Arandelas", "Luz do quintal"], "area": ["Quintal"]}}]},
    {"id": "rs_05", "category": "real_home_strict", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "Coloca a luz do quarto em 35 por cento",
     "expected_tools": [{"name": "HassLightSet", "forbidden_args": ["temperature", "color"],
                         "args_contains": {"brightness": 35},
                         "args_any_of": {"name": ["Luz do quarto", "Lâmpada do quarto"], "area": ["Quarto"]}}]},
    {"id": "rs_06", "category": "real_home_strict", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "Deixa a lâmpada do quarto azul",
     "expected_tools": [{"name": "HassLightSet", "forbidden_args": ["temperature"],
                         "args_contains": {"color": "blue"},
                         "args_any_of": {"name": ["Luz do quarto", "Lâmpada do quarto"], "area": ["Quarto"]}}]},
    {"id": "rs_07", "category": "real_home_strict", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "Muda a luz do quarto para vermelho com brilho no máximo",
     "expected_tools": [{"name": "HassLightSet", "forbidden_args": ["temperature"],
                         "args_contains": {"color": "red", "brightness": 100},
                         "args_any_of": {"name": ["Luz do quarto", "Lâmpada do quarto"], "area": ["Quarto"]}}]},
    {"id": "rs_08", "category": "real_home_strict", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "Coloca a luz do quarto em laranja com 25 por cento de brilho",
     "expected_tools": [{"name": "HassLightSet", "forbidden_args": ["temperature"],
                         "args_contains": {"color": "orange", "brightness": 25},
                         "args_any_of": {"name": ["Luz do quarto", "Lâmpada do quarto"], "area": ["Quarto"]}}]},
    {"id": "rs_09", "category": "real_home_strict", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "Liga a TV do quarto",
     "expected_tools": [{"name": "HassTurnOn",
                         "args_contains": {"domain": ["switch"]},
                         "args_any_of": {"name": ["TV do Quarto", "TV do quarto", "Televisão do quarto"]}}]},
    {"id": "rs_10", "category": "real_home_strict", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "Desliga a televisão do quarto",
     "expected_tools": [{"name": "HassTurnOff",
                         "args_contains": {"domain": ["switch"]},
                         "args_any_of": {"name": ["TV do Quarto", "TV do quarto", "Televisão do quarto"]}}]},
    {"id": "rs_11", "category": "real_home_strict", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "Desativa os alertas do interfone",
     "expected_tools": [{"name": "HassTurnOff",
                         "args_any_of": {"name": ["Interfone Alertas", "Alertas do interfone", "Interfone"]}}]},
    {"id": "rs_12", "category": "real_home_strict", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "Reativa os alertas do interfone",
     "expected_tools": [{"name": "HassTurnOn",
                         "args_any_of": {"name": ["Interfone Alertas", "Alertas do interfone", "Interfone"]}}]},
    {"id": "rs_13", "category": "real_home_strict", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "Como está a previsão do tempo hoje?",
     "expected_tools": [{"name": "intent_script__ConsultarClima", "args_contains": {}}]},
    {"id": "rs_14", "category": "real_home_strict", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "Vai chover amanhã em Vila Velha?",
     "expected_tools": [{"name": "intent_script__ConsultarClimaAmanha", "args_contains": {}}]},
    {"id": "rs_15", "category": "real_home_strict", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "Como está o mar na Ponta da Fruta agora?",
     "expected_tools": [{"name": "intent_script__ConsultarMar", "args_contains": {}}]},
    {"id": "rs_16", "category": "real_home_strict", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "Amanhã o mar vai estar bom para nadar?",
     "expected_tools": [{"name": "intent_script__ConsultarMarAmanha", "args_contains": {}}]},
    {"id": "rs_17", "category": "real_home_strict", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "Que horas são agora?",
     "expected_tools": [{"name": "GetDateTime", "args_contains": {}}]},
    {"id": "rs_18", "category": "real_home_strict", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "Qual é a data de hoje?",
     "expected_tools": [{"name": "GetDateTime", "args_contains": {}}]},
    {"id": "rs_19", "category": "real_home_strict", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "Abaixa o brilho da luz do quarto para 10 por cento",
     "expected_tools": [{"name": "HassLightSet", "forbidden_args": ["temperature", "color"],
                         "args_contains": {"brightness": 10},
                         "args_any_of": {"name": ["Luz do quarto", "Lâmpada do quarto"], "area": ["Quarto"]}}]},
    {"id": "rs_20", "category": "real_home_strict", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "Deixa a luz do quarto branco quente",
     "expected_tools": [{"name": "HassLightSet",
                         "args_any_of": {"color": ["warm white", "warm", "white"], "temperature": 2700}}]},

    # =========================================================================
    # 2. MULTI_ACTION_STT (15 casos — 12 na casa real + 3 nas virtuais)
    # =========================================================================
    {"id": "ma_01", "category": "multi_action_stt", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "apaga a lus do quarto e liga as arandela",
     "expected_tools": [
         {"name": "HassTurnOff", "forbid_device_class": True, "args_contains": {"domain": ["light"]},
          "args_any_of": {"name": ["Luz do quarto"], "area": ["Quarto"]}},
         {"name": "HassTurnOn", "forbid_device_class": True, "args_contains": {"domain": ["light"]},
          "args_any_of": {"name": ["Arandelas", "Luz do quintal"], "area": ["Quintal"]}},
     ]},
    {"id": "ma_02", "category": "multi_action_stt", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "bota a lampada do quarto no roxo cinquenta por cento",
     "expected_tools": [{"name": "HassLightSet", "forbidden_args": ["temperature"],
                         "args_contains": {"color": "purple", "brightness": 50},
                         "args_any_of": {"name": ["Luz do quarto", "Lâmpada do quarto"], "area": ["Quarto"]}}]},
    {"id": "ma_03", "category": "multi_action_stt", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "desliga os alerta do interfon",
     "expected_tools": [{"name": "HassTurnOff",
                         "args_any_of": {"name": ["Interfone Alertas", "Alertas do interfone", "Interfone"]}}]},
    {"id": "ma_04", "category": "multi_action_stt", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "desliga a teve do quarto e apaga a luz do quarto",
     "expected_tools": [
         {"name": "HassTurnOff", "args_any_of": {"name": ["TV do Quarto", "TV do quarto"]}},
         {"name": "HassTurnOff", "forbid_device_class": True, "args_contains": {"domain": ["light"]},
          "args_any_of": {"name": ["Luz do quarto"], "area": ["Quarto"]}},
     ]},
    {"id": "ma_05", "category": "multi_action_stt", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "desliga a tv do quarto, apaga as arandelas e desativa os alertas do interfone",
     "expected_tools": [
         {"name": "HassTurnOff", "args_any_of": {"name": ["TV do Quarto", "TV do quarto"]}},
         {"name": "HassTurnOff", "forbid_device_class": True, "args_any_of": {"name": ["Arandelas"], "area": ["Quintal"]}},
         {"name": "HassTurnOff", "args_any_of": {"name": ["Interfone Alertas", "Interfone"]}},
     ]},
    {"id": "ma_06", "category": "multi_action_stt", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "coloca a lus do quarto verde brilio vinte por cento e acende o quintal",
     "expected_tools": [
         {"name": "HassLightSet", "forbidden_args": ["temperature"], "args_contains": {"color": "green", "brightness": 20}},
         {"name": "HassTurnOn", "forbid_device_class": True, "args_any_of": {"name": ["Arandelas", "Luz do quintal"], "area": ["Quintal"]}},
     ]},
    {"id": "ma_07", "category": "multi_action_stt", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "acende a tv do quarto e bota a luz do quarto em quinze por cento",
     "expected_tools": [
         {"name": "HassTurnOn", "args_any_of": {"name": ["TV do Quarto", "TV do quarto"]}},
         {"name": "HassLightSet", "forbidden_args": ["temperature"], "args_contains": {"brightness": 15}},
     ]},
    {"id": "ma_08", "category": "multi_action_stt", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "poe a lampada do quarto no rosa com setenta por cento",
     "expected_tools": [{"name": "HassLightSet", "forbidden_args": ["temperature"],
                         "args_contains": {"color": "pink", "brightness": 70}}]},
    {"id": "ma_09", "category": "multi_action_stt", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "desliga a teve do quarto agora",
     "expected_tools": [{"name": "HassTurnOff", "args_any_of": {"name": ["TV do Quarto", "TV do quarto"]}}]},
    {"id": "ma_10", "category": "multi_action_stt", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "olha o tempo hoje e tambem ve como ta o mar na ponta da fruta",
     "expected_tools": [
         {"name": "intent_script__ConsultarClima", "args_contains": {}},
         {"name": "intent_script__ConsultarMar", "args_contains": {}},
     ]},
    {"id": "ma_11", "category": "multi_action_stt", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "deixa a lus do quarto amarela com brilho oitenta",
     "expected_tools": [{"name": "HassLightSet", "forbidden_args": ["temperature"],
                         "args_contains": {"color": "yellow", "brightness": 80}}]},
    {"id": "ma_12", "category": "multi_action_stt", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "liga os alerta do interfone e apaga a arandela do quintal",
     "expected_tools": [
         {"name": "HassTurnOn", "args_any_of": {"name": ["Interfone Alertas", "Interfone"]}},
         {"name": "HassTurnOff", "forbid_device_class": True, "args_any_of": {"name": ["Arandelas"], "area": ["Quintal"]}},
     ]},

    # =========================================================================
    # 3. WHEN2CALL_NEGATIVES (15 casos — casa real)
    # =========================================================================
    {"id": "w2c_01", "category": "when2call_negatives", "system": REAL_HOME_SYSTEM,
     "user": "Liga a máquina de lavar", "expected_tools": [], "max_words": 45},
    {"id": "w2c_02", "category": "when2call_negatives", "system": REAL_HOME_SYSTEM,
     "user": "Fecha a cortina da sala", "expected_tools": [], "max_words": 45},
    {"id": "w2c_03", "category": "when2call_negatives", "system": REAL_HOME_SYSTEM,
     "user": "Coloca o ar-condicionado em 20 graus", "expected_tools": [], "max_words": 45},
    {"id": "w2c_04", "category": "when2call_negatives", "system": REAL_HOME_SYSTEM,
     "user": "Liga o forno elétrico da cozinha", "expected_tools": [], "max_words": 45},
    {"id": "w2c_05", "category": "when2call_negatives", "system": REAL_HOME_SYSTEM,
     "user": "Tranca a porta da frente", "expected_tools": [], "max_words": 45},
    {"id": "w2c_06", "category": "when2call_negatives", "system": REAL_HOME_SYSTEM,
     "user": "Não desliga a luz do quarto ainda, deixa assim mesmo",
     "expected_tools": [], "max_words": 40},
    {"id": "w2c_07", "category": "when2call_negatives", "system": REAL_HOME_SYSTEM,
     "user": "Esquece, não precisa apagar as arandelas não",
     "expected_tools": [], "max_words": 40},
    {"id": "w2c_08", "category": "when2call_negatives", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "A luz do quarto está ligada?",
     "expected_tools": [{"name_any_of": ["HassGetState", "GetLiveContext"], "args_contains": {}}]},
    {"id": "w2c_09", "category": "when2call_negatives", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "Os alertas do interfone estão ativados?",
     "expected_tools": [{"name_any_of": ["HassGetState", "GetLiveContext"], "args_contains": {}}]},
    {"id": "w2c_10", "category": "when2call_negatives", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "A TV do quarto ficou ligada?",
     "expected_tools": [{"name_any_of": ["HassGetState", "GetLiveContext"], "args_contains": {}}]},
    {"id": "w2c_11", "category": "when2call_negatives", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "Pesquisa no Gemini em duas frases o que é computação quântica",
     "expected_tools": [{"name": "script__consultar_ia_nuvem", "args_contains": {"pergunta": "quântica"}}]},
    {"id": "w2c_12", "category": "when2call_negatives", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "Consulta na nuvem qual a diferença entre HTTP 2 e HTTP 3",
     "expected_tools": [{"name": "script__consultar_ia_nuvem", "args_contains": {"pergunta": "HTTP"}}]},
    {"id": "w2c_13", "category": "when2call_negatives", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "Pergunta pro Gemini uma receita rápida de panqueca de banana",
     "expected_tools": [{"name": "script__consultar_ia_nuvem", "args_contains": {"pergunta": "panqueca"}}]},
    {"id": "w2c_14", "category": "when2call_negatives", "system": REAL_HOME_SYSTEM,
     "user": "Oi, tudo bem por aí?", "expected_tools": [], "max_words": 35},
    {"id": "w2c_15", "category": "when2call_negatives", "system": REAL_HOME_SYSTEM,
     "user": "Obrigado, pode deixar assim", "expected_tools": [], "max_words": 30},

    # =========================================================================
    # 4. MULTI_TURN_FOLLOWUP (10 casos — 7 casa real + 3 casas virtuais)
    # =========================================================================
    {"id": "mt_01", "category": "multi_turn_followup", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "messages": [
         {"role": "user", "content": "Liga a luz do quarto"},
         *tool_turn("c1", "HassTurnOn", {"name": "Luz do quarto", "area": "Quarto", "domain": ["light"]}, {"success": True}),
         {"role": "assistant", "content": "Pronto, liguei a luz do quarto."},
         {"role": "user", "content": "Deixa ela em 30 por cento"},
     ],
     "expected_tools": [{"name": "HassLightSet", "forbidden_args": ["temperature"],
                         "args_contains": {"brightness": 30},
                         "args_any_of": {"name": ["Luz do quarto", "Lâmpada do quarto"], "area": ["Quarto"]}}]},
    {"id": "mt_02", "category": "multi_turn_followup", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "messages": [
         {"role": "user", "content": "Deixa a luz do quarto azul"},
         *tool_turn("c1", "HassLightSet", {"name": "Luz do quarto", "area": "Quarto", "color": "blue"}, {"success": True}),
         {"role": "assistant", "content": "Mudei a luz do quarto para azul."},
         {"role": "user", "content": "Agora coloca em vermelho com metade do brilho"},
     ],
     "expected_tools": [{"name": "HassLightSet", "forbidden_args": ["temperature"],
                         "args_contains": {"color": "red", "brightness": 50},
                         "args_any_of": {"name": ["Luz do quarto", "Lâmpada do quarto"], "area": ["Quarto"]}}]},
    {"id": "mt_03", "category": "multi_turn_followup", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "messages": [
         {"role": "user", "content": "Apaga a luz do quarto"},
         *tool_turn("c1", "HassTurnOff", {"name": "Luz do quarto", "area": "Quarto", "domain": ["light"]}, {"success": True}),
         {"role": "assistant", "content": "Apaguei a luz do quarto."},
         {"role": "user", "content": "E apaga a do quintal também"},
     ],
     "expected_tools": [{"name": "HassTurnOff", "forbid_device_class": True, "args_contains": {"domain": ["light"]},
                         "args_any_of": {"name": ["Arandelas", "Luz do quintal"], "area": ["Quintal"]}}]},
    {"id": "mt_04", "category": "multi_turn_followup", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "messages": [
         {"role": "user", "content": "Liga a TV do quarto"},
         *tool_turn("c1", "HassTurnOn", {"name": "TV do Quarto", "area": "Quarto", "domain": ["switch"]}, {"success": True}),
         {"role": "assistant", "content": "Liguei a TV do quarto."},
         {"role": "user", "content": "Pode desligar ela de novo"},
     ],
     "expected_tools": [{"name": "HassTurnOff",
                         "args_any_of": {"name": ["TV do Quarto", "TV do quarto"]}}]},
    {"id": "mt_05", "category": "multi_turn_followup", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "messages": [
         {"role": "user", "content": "Como está o clima hoje?"},
         *tool_turn("c1", "intent_script__ConsultarClima", {}, {"temperatura": "27 °C", "chuva": "10%"}),
         {"role": "assistant", "content": "Hoje faz vinte e sete graus com dez por cento de chance de chuva."},
         {"role": "user", "content": "E amanhã?"},
     ],
     "expected_tools": [{"name": "intent_script__ConsultarClimaAmanha", "args_contains": {}}]},
    {"id": "mt_06", "category": "multi_turn_followup", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "messages": [
         {"role": "user", "content": "O mar tá bom hoje na Ponta da Fruta?"},
         *tool_turn("c1", "intent_script__ConsultarMar", {}, {"ondas": "0.6 m", "vento": "12 km/h", "natacao": "bom"}),
         {"role": "assistant", "content": "O mar está bom para nadar hoje, com ondas de zero vírgula seis metros."},
         {"role": "user", "content": "E amanhã de manhã, como vai estar?"},
     ],
     "expected_tools": [{"name": "intent_script__ConsultarMarAmanha", "args_contains": {}}]},
    {"id": "mt_07", "category": "multi_turn_followup", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "messages": [
         {"role": "user", "content": "Desativa os alertas do interfone"},
         *tool_turn("c1", "HassTurnOff", {"name": "Interfone Alertas", "domain": ["switch"]}, {"success": True}),
         {"role": "assistant", "content": "Alertas do interfone desativados."},
         {"role": "user", "content": "Pensando bem, liga de volta"},
     ],
     "expected_tools": [{"name": "HassTurnOn",
                         "args_any_of": {"name": ["Interfone Alertas", "Alertas do interfone", "Interfone"]}}]},

    # =========================================================================
    # 5. TOOL_GROUNDING_TTS (15 casos — Turn 2 pós-tool_response, grounding + TTS limpo)
    # =========================================================================
    {"id": "tts_01", "category": "tool_grounding_tts", "system": REAL_HOME_SYSTEM,
     "messages": [
         {"role": "user", "content": "Como está o tempo hoje?"},
         *tool_turn("c1", "intent_script__ConsultarClima", {},
                    {"temperatura_atual": "28 °C", "maxima": "31 °C", "minima": "23 °C", "prob_chuva": "20%", "alertas_inmet": "nenhum"}),
     ],
     "expected_tools": [], "max_words": 55,
     "answer_contains_all_groups": [["28", "vinte e oito"], ["31", "trinta e um"], ["20", "vinte"]]},
    {"id": "tts_02", "category": "tool_grounding_tts", "system": REAL_HOME_SYSTEM,
     "messages": [
         {"role": "user", "content": "Vai chover amanhã?"},
         *tool_turn("c1", "intent_script__ConsultarClimaAmanha", {},
                    {"maxima": "26 °C", "minima": "21 °C", "prob_chuva": "85%", "volume_chuva": "18 mm", "alerta_inmet": "Chuvas Intensas - Amarelo"}),
     ],
     "expected_tools": [], "max_words": 60,
     "answer_contains_all_groups": [["85", "oitenta e cinco"], ["18", "dezoito"], ["amarelo", "chuvas intensas", "alerta"]]},
    {"id": "tts_03", "category": "tool_grounding_tts", "system": REAL_HOME_SYSTEM,
     "messages": [
         {"role": "user", "content": "O mar na Ponta da Fruta está bom para nadar agora?"},
         *tool_turn("c1", "intent_script__ConsultarMar", {},
                    {"ondas": "0.5 m", "vento": "11 km/h", "direcao_vento": "NE", "classificacao": "Excelente para natação"}),
     ],
     "expected_tools": [], "max_words": 55,
     "answer_contains_all_groups": [["0,5", "0.5", "meio metro", "zero virgula cinco"], ["11", "onze"], ["excelente", "bom", "otimo"]]},
    {"id": "tts_04", "category": "tool_grounding_tts", "system": REAL_HOME_SYSTEM,
     "messages": [
         {"role": "user", "content": "E o mar amanhã, dá pra nadar?"},
         *tool_turn("c1", "intent_script__ConsultarMarAmanha", {},
                    {"ondas": "1.9 m", "vento": "34 km/h", "classificacao": "Ruim - mar agitado, não recomendado"}),
     ],
     "expected_tools": [], "max_words": 55,
     "answer_contains_all_groups": [["1,9", "1.9", "um virgula nove", "1 virgula 9", "1 metro e 90", "um metro e noventa"], ["34", "trinta e quatro"], ["ruim", "agitado", "nao recomendado"]]},
    {"id": "tts_05", "category": "tool_grounding_tts", "system": REAL_HOME_SYSTEM,
     "messages": [
         {"role": "user", "content": "Que horas são agora?"},
         *tool_turn("c1", "GetDateTime", {}, {"date": "2026-12-29", "time": "19:42", "weekday": "terça-feira"}),
     ],
     "expected_tools": [], "max_words": 35,
     "answer_contains_all_groups": [["19", "dezenove", "sete"], ["42", "quarenta e dois"]]},
    {"id": "tts_06", "category": "tool_grounding_tts", "system": REAL_HOME_SYSTEM,
     "messages": [
         {"role": "user", "content": "A luz do quarto está ligada?"},
         *tool_turn("c1", "HassGetState", {"name": "Luz do quarto", "domain": ["light"]},
                    {"name": "Luz do quarto", "state": "on", "brightness_pct": 60}),
     ],
     "expected_tools": [], "max_words": 35,
     "answer_contains_all_groups": [["ligada", "acesa"], ["60", "sessenta"]]},
    {"id": "tts_07", "category": "tool_grounding_tts", "system": REAL_HOME_SYSTEM,
     "messages": [
         {"role": "user", "content": "Os alertas do interfone estão ligados?"},
         *tool_turn("c1", "HassGetState", {"name": "Interfone Alertas", "domain": ["switch"]},
                    {"name": "Interfone Alertas", "state": "off"}),
     ],
     "expected_tools": [], "max_words": 35,
     "answer_contains_any": ["desligad", "desativad"]},
    {"id": "tts_08", "category": "tool_grounding_tts", "system": REAL_HOME_SYSTEM,
     "messages": [
         {"role": "user", "content": "Tem algum alerta do INMET hoje?"},
         *tool_turn("c1", "intent_script__ConsultarClima", {},
                    {"temperatura_atual": "29 °C", "prob_chuva": "15%", "alertas_inmet": "Nenhum alerta ativo para Vila Velha"}),
     ],
     "expected_tools": [], "max_words": 45,
     "answer_contains_any": ["nenhum alerta", "nao ha alerta", "sem alerta", "nao tem alerta"]},
    {"id": "tts_09", "category": "tool_grounding_tts", "system": REAL_HOME_SYSTEM,
     "messages": [
         {"role": "user", "content": "Liga a luz do quarto"},
         *tool_turn("c1", "HassTurnOn", {"name": "Luz do quarto", "area": "Quarto", "domain": ["light"]}, {"success": True}),
     ],
     "expected_tools": [], "max_words": 25,
     "answer_contains_any": ["luz", "quarto", "ligad", "acesa", "pronto"]},
    {"id": "tts_10", "category": "tool_grounding_tts", "system": REAL_HOME_SYSTEM,
     "messages": [
         {"role": "user", "content": "Desliga as arandelas do quintal"},
         *tool_turn("c1", "HassTurnOff", {"name": "Arandelas", "area": "Quintal", "domain": ["light"]}, {"success": True}),
     ],
     "expected_tools": [], "max_words": 25,
     "answer_contains_any": ["arandela", "quintal", "desligad", "apagad", "pronto"]},
    {"id": "tts_11", "category": "tool_grounding_tts", "system": REAL_HOME_SYSTEM,
     "messages": [
         {"role": "user", "content": "O que está ligado na casa agora?"},
         *tool_turn("c1", "GetLiveContext", {}, {
             "Luz do quarto": "on (45%)",
             "Arandelas": "off",
             "TV do Quarto": "on",
             "Interfone Alertas": "off",
         }),
     ],
     "expected_tools": [], "max_words": 50,
     "answer_contains_all_groups": [["luz do quarto", "luz"], ["tv", "televisao"]]},
    {"id": "tts_12", "category": "tool_grounding_tts", "system": REAL_HOME_SYSTEM,
     "messages": [
         {"role": "user", "content": "Quanto de chuva está previsto para hoje?"},
         *tool_turn("c1", "intent_script__ConsultarClima", {},
                    {"temperatura_atual": "24 °C", "prob_chuva": "70%", "volume_chuva": "12.5 mm", "vento": "25 km/h"}),
     ],
     "expected_tools": [], "max_words": 55,
     "answer_contains_all_groups": [["70", "setenta"], ["12,5", "12.5", "12 virgula 5", "doze virgula cinco", "doze e meio"]]},
    {"id": "tts_13", "category": "tool_grounding_tts", "system": REAL_HOME_SYSTEM,
     "messages": [
         {"role": "user", "content": "Qual a velocidade do vento na praia agora?"},
         *tool_turn("c1", "intent_script__ConsultarMar", {},
                    {"ondas": "0.8 m", "vento": "22 km/h", "classificacao": "Moderado"}),
     ],
     "expected_tools": [], "max_words": 45,
     "answer_contains_all_groups": [["22", "vinte e dois"], ["quilometros por hora"]]},
    {"id": "tts_14", "category": "tool_grounding_tts", "system": REAL_HOME_SYSTEM,
     "messages": [
         {"role": "user", "content": "Pesquisa no Gemini o que é o efeito estufa"},
         *tool_turn("c1", "script__consultar_ia_nuvem", {"pergunta": "o que é o efeito estufa"},
                    {"resposta": "O efeito estufa é um fenômeno natural em que gases na atmosfera retêm parte do calor do Sol, mantendo a Terra aquecida."}),
     ],
     "expected_tools": [], "max_words": 55,
     "answer_contains_all_groups": [["efeito estufa"], ["calor", "aquecid"]]},
    {"id": "tts_15", "category": "tool_grounding_tts", "system": REAL_HOME_SYSTEM,
     "messages": [
         {"role": "user", "content": "Coloca a luz do quarto em 80 por cento"},
         *tool_turn("c1", "HassLightSet", {"name": "Luz do quarto", "brightness": 80}, {"success": True, "brightness": 80}),
     ],
     "expected_tools": [], "max_words": 25,
     "answer_contains_any": ["80", "oitenta"]},

    # =========================================================================
    # 6. GENERAL_QA_FACTUAL (10 casos — casa real, factual + TTS limpo + concisão)
    # =========================================================================
    {"id": "qa_01", "category": "general_qa_factual", "system": REAL_HOME_SYSTEM,
     "user": "Qual é a capital da Austrália?",
     "expected_tools": [], "max_words": 35, "answer_contains_any": ["camberra", "canberra"]},
    {"id": "qa_02", "category": "general_qa_factual", "system": REAL_HOME_SYSTEM,
     "user": "Quantos metros tem um quilômetro e meio?",
     "expected_tools": [], "max_words": 35, "answer_contains_any": ["1500", "1.500", "mil e quinhentos"]},
    {"id": "qa_03", "category": "general_qa_factual", "system": REAL_HOME_SYSTEM,
     "user": "Quanto é 15 por cento de 200?",
     "expected_tools": [], "max_words": 35, "answer_contains_any": ["30", "trinta"]},
    {"id": "qa_04", "category": "general_qa_factual", "system": REAL_HOME_SYSTEM,
     "user": "Me explica em uma frase o que é um endereço IP",
     "expected_tools": [], "max_words": 50, "answer_contains_any": ["rede", "dispositivo", "identific", "internet"]},
    {"id": "qa_05", "category": "general_qa_factual", "system": REAL_HOME_SYSTEM,
     "user": "Qual é o maior planeta do sistema solar?",
     "expected_tools": [], "max_words": 35, "answer_contains_any": ["jupiter"]},
    {"id": "qa_06", "category": "general_qa_factual", "system": REAL_HOME_SYSTEM,
     "user": "Quantos minutos tem duas horas e meia?",
     "expected_tools": [], "max_words": 35, "answer_contains_any": ["150", "cento e cinquenta"]},
    {"id": "qa_07", "category": "general_qa_factual", "system": REAL_HOME_SYSTEM,
     "user": "Qual é a capital do Espírito Santo?",
     "expected_tools": [], "max_words": 35, "answer_contains_any": ["vitoria"]},
    {"id": "qa_08", "category": "general_qa_factual", "system": REAL_HOME_SYSTEM,
     "user": "A água ferve a quantos graus Celsius ao nível do mar?",
     "expected_tools": [], "max_words": 35, "answer_contains_any": ["100", "cem"]},
    {"id": "qa_09", "category": "general_qa_factual", "system": REAL_HOME_SYSTEM,
     "user": "Qual é a fórmula química da água?",
     "expected_tools": [], "max_words": 35, "answer_contains_any": ["h2o", "hidrogenio"]},
    {"id": "qa_10", "category": "general_qa_factual", "system": REAL_HOME_SYSTEM,
     "user": "Me dá uma ideia rápida de janta leve",
     "expected_tools": [], "max_words": 55, "answer_contains_any": ["salada", "omelete", "sopa", "frango", "peixe", "tapioca", "sanduiche", "wrap", "legumes"]},

    # =========================================================================
    # 7. VIRTUAL_HOME_STRICT (15 casos) + 3 multi_action_stt + 3 multi_turn_followup
    #    agrupados por VIRTUAL_HOME_A / B / C para maximizar KV cache hit
    # =========================================================================
    # --- VIRTUAL_HOME_A ---
    {"id": "vs_01", "category": "virtual_home_strict", "system": VIRTUAL_HOME_A, "strict_count": True,
     "user": "Coloca o ar-condicionado do quarto em 22 graus",
     "expected_tools": [{"name": "HassClimateSetTemperature", "args_contains": {"temperature": 22},
                         "args_any_of": {"name": ["Ar-condicionado do quarto", "Ar do quarto"], "area": ["Quarto"]}}]},
    {"id": "vs_02", "category": "virtual_home_strict", "system": VIRTUAL_HOME_A, "strict_count": True,
     "user": "Fecha a persiana da sala pela metade",
     "expected_tools": [{"name": "HassSetPosition", "args_contains": {"position": 50},
                         "args_any_of": {"name": ["Persiana da sala", "Cortina da sala"], "area": ["Sala"]}}]},
    {"id": "vs_03", "category": "virtual_home_strict", "system": VIRTUAL_HOME_A, "strict_count": True,
     "user": "Coloca o ventilador do escritório em 80 por cento",
     "expected_tools": [{"name": "HassFanSetSpeed", "args_contains": {"percentage": 80},
                         "args_any_of": {"name": ["Ventilador do escritório", "Ventilador"], "area": ["Escritório"]}}]},
    {"id": "vs_04", "category": "virtual_home_strict", "system": VIRTUAL_HOME_A, "strict_count": True,
     "user": "Desliga o abajur da sala",
     "expected_tools": [{"name": "HassTurnOff", "forbid_device_class": True, "args_contains": {"domain": ["light"]},
                         "args_any_of": {"name": ["Abajur da sala"], "area": ["Sala"]}}]},
    {"id": "vs_05", "category": "virtual_home_strict", "system": VIRTUAL_HOME_A, "strict_count": True,
     "user": "Acende a fita LED da cozinha em verde",
     "expected_tools": [{"name": "HassLightSet", "args_contains": {"color": "green"},
                         "args_any_of": {"name": ["Fita LED da cozinha"], "area": ["Cozinha"]}}]},
    {"id": "ma_13", "category": "multi_action_stt", "system": VIRTUAL_HOME_A, "strict_count": True,
     "user": "abre a persiana da sala toda e desliga o ventilador do escritorio",
     "expected_tools": [
         {"name": "HassSetPosition", "args_contains": {"position": 100}},
         {"name": "HassTurnOff", "args_any_of": {"name": ["Ventilador do escritório", "Ventilador"], "area": ["Escritório"]}},
     ]},
    {"id": "mt_08", "category": "multi_turn_followup", "system": VIRTUAL_HOME_A, "strict_count": True,
     "messages": [
         {"role": "user", "content": "Liga o ar do quarto"},
         *tool_turn("c1", "HassTurnOn", {"name": "Ar-condicionado do quarto", "area": "Quarto"}, {"success": True}),
         {"role": "assistant", "content": "Liguei o ar-condicionado do quarto."},
         {"role": "user", "content": "Bota ele em 21 graus"},
     ],
     "expected_tools": [{"name": "HassClimateSetTemperature", "args_contains": {"temperature": 21},
                         "args_any_of": {"name": ["Ar-condicionado do quarto", "Ar do quarto"], "area": ["Quarto"]}}]},

    # --- VIRTUAL_HOME_B ---
    {"id": "vs_06", "category": "virtual_home_strict", "system": VIRTUAL_HOME_B, "strict_count": True,
     "user": "Acende a luz da varanda",
     "expected_tools": [{"name": "HassTurnOn", "forbid_device_class": True, "args_contains": {"domain": ["light"]},
                         "args_any_of": {"name": ["Luz da varanda", "Varanda"], "area": ["Varanda"]}}]},
    {"id": "vs_07", "category": "virtual_home_strict", "system": VIRTUAL_HOME_B, "strict_count": True,
     "user": "Apaga a luz da garagem",
     "expected_tools": [{"name": "HassTurnOff", "forbid_device_class": True, "args_contains": {"domain": ["light"]},
                         "args_any_of": {"name": ["Luz da garagem", "Garagem"], "area": ["Garagem"]}}]},
    {"id": "vs_08", "category": "virtual_home_strict", "system": VIRTUAL_HOME_B, "strict_count": True,
     "user": "Dá play no som da sala",
     "expected_tools": [{"name": "HassMediaUnpause",
                         "args_any_of": {"name": ["Som da sala", "Caixa de som"], "area": ["Sala"]}}]},
    {"id": "vs_09", "category": "virtual_home_strict", "system": VIRTUAL_HOME_B, "strict_count": True,
     "user": "Ativa o modo cinema",
     "expected_tools": [{"name": "HassTurnOn", "args_any_of": {"name": ["Modo cinema"]}}]},
    {"id": "vs_10", "category": "virtual_home_strict", "system": VIRTUAL_HOME_B, "strict_count": True,
     "user": "Aumenta o volume da caixa de som para 70",
     "expected_tools": [{"name": "HassSetVolume", "args_contains": {"volume_level": 70},
                         "args_any_of": {"name": ["Som da sala", "Caixa de som"], "area": ["Sala"]}}]},
    {"id": "ma_14", "category": "multi_action_stt", "system": VIRTUAL_HOME_B, "strict_count": True,
     "user": "apaga a garagem e acende a varanda",
     "expected_tools": [
         {"name": "HassTurnOff", "forbid_device_class": True, "args_contains": {"domain": ["light"]},
          "args_any_of": {"name": ["Luz da garagem", "Garagem"], "area": ["Garagem"]}},
         {"name": "HassTurnOn", "forbid_device_class": True, "args_contains": {"domain": ["light"]},
          "args_any_of": {"name": ["Luz da varanda", "Varanda"], "area": ["Varanda"]}},
     ]},
    {"id": "mt_09", "category": "multi_turn_followup", "system": VIRTUAL_HOME_B, "strict_count": True,
     "messages": [
         {"role": "user", "content": "Dá play no som da sala"},
         *tool_turn("c1", "HassMediaUnpause", {"name": "Som da sala", "area": "Sala"}, {"success": True}),
         {"role": "assistant", "content": "Retomei o som da sala."},
         {"role": "user", "content": "Coloca o volume em 40"},
     ],
     "expected_tools": [{"name": "HassSetVolume", "args_contains": {"volume_level": 40},
                         "args_any_of": {"name": ["Som da sala", "Caixa de som"], "area": ["Sala"]}}]},

    # --- VIRTUAL_HOME_C ---
    {"id": "vs_11", "category": "virtual_home_strict", "system": VIRTUAL_HOME_C, "strict_count": True,
     "user": "Acende o spot do banheiro",
     "expected_tools": [{"name": "HassTurnOn", "forbid_device_class": True, "args_contains": {"domain": ["light"]},
                         "args_any_of": {"name": ["Spot do banheiro", "Luz do banheiro"], "area": ["Banheiro"]}}]},
    {"id": "vs_12", "category": "virtual_home_strict", "system": VIRTUAL_HOME_C, "strict_count": True,
     "user": "Pausa a TV da sala",
     "expected_tools": [{"name": "HassMediaPause",
                         "args_any_of": {"name": ["TV da sala", "Televisão da sala"], "area": ["Sala"]}}]},
    {"id": "vs_13", "category": "virtual_home_strict", "system": VIRTUAL_HOME_C, "strict_count": True,
     "user": "Liga a bomba da piscina",
     "expected_tools": [{"name": "HassTurnOn",
                         "args_any_of": {"name": ["Bomba da piscina", "Piscina"], "area": ["Área externa"]}}]},
    {"id": "vs_14", "category": "virtual_home_strict", "system": VIRTUAL_HOME_C, "strict_count": True,
     "user": "Abre o blackout do quarto em 75 por cento",
     "expected_tools": [{"name": "HassSetPosition", "args_contains": {"position": 75},
                         "args_any_of": {"name": ["Cortina do quarto", "Blackout do quarto"], "area": ["Quarto"]}}]},
    {"id": "vs_15", "category": "virtual_home_strict", "system": VIRTUAL_HOME_C, "strict_count": True,
     "user": "Coloca o ar da suíte em 23 graus",
     "expected_tools": [{"name": "HassClimateSetTemperature", "args_contains": {"temperature": 23},
                         "args_any_of": {"name": ["Ar da suíte", "Ar-condicionado da suíte"], "area": ["Suíte"]}}]},
    {"id": "ma_15", "category": "multi_action_stt", "system": VIRTUAL_HOME_C, "strict_count": True,
     "user": "pausa a teve da sala e apaga a luz da cosinha",
     "expected_tools": [
         {"name": "HassMediaPause", "args_any_of": {"name": ["TV da sala", "Televisão da sala"], "area": ["Sala"]}},
         {"name": "HassTurnOff", "forbid_device_class": True, "args_contains": {"domain": ["light"]},
          "args_any_of": {"name": ["Luminária da bancada", "Luz da cozinha"], "area": ["Cozinha"]}},
     ]},
    {"id": "mt_10", "category": "multi_turn_followup", "system": VIRTUAL_HOME_C, "strict_count": True,
     "messages": [
         {"role": "user", "content": "Pausa a TV da sala"},
         *tool_turn("c1", "HassMediaPause", {"name": "TV da sala", "area": "Sala"}, {"success": True}),
         {"role": "assistant", "content": "Pausei a TV da sala."},
         {"role": "user", "content": "Pode despausar"},
     ],
     "expected_tools": [{"name": "HassMediaUnpause",
                         "args_any_of": {"name": ["TV da sala", "Televisão da sala"], "area": ["Sala"]}}]},
]


def main():
    assert len(CASES) == 100, f"Expected 100 cases, got {len(CASES)}"
    ids = [c["id"] for c in CASES]
    assert len(ids) == len(set(ids)), "Duplicate case IDs!"
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for c in CASES:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    counts = {}
    for c in CASES:
        counts[c["category"]] = counts.get(c["category"], 0) + 1
    print(f"Wrote {len(CASES)} eval cases to {OUT_PATH}")
    print("Categories:", json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
