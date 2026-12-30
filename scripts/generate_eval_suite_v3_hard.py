#!/usr/bin/env python3
"""
Gera a suíte v3 HARD / ADVERSARIAL de 100 casos (eval_ha_ptbr_v3_hard_100.jsonl).
Desenhada para separar modelos realmente prontos para produção de modelos que só
decoraram padrões simples. Cobre 7 categorias difíceis:
  1. self_correction_conflict (15)  — usuário muda de ideia / se corrige / cancela no meio da frase
  2. adversarial_stt_slang (15)     — STT brasileiro bem ruidoso, gírias, abreviações e erros fonéticos
  3. deep_multiturn_reasoning (15)  — 3-4 turnos com troca de foco, pronomes ambíguos e conta mental
  4. when2call_traps_partial (15)   — perguntas hipotéticas, devices inexistentes e frases híbridas parciais
  5. dense_json_grounding (15)      — JSON denso com comparação entre dias, filtros específicos e TTS estrito
  6. cloud_vs_local_routing (10)    — fronteira difícil entre Gemini nuvem, tools locais e resposta direta
  7. complex_virtual_home (15)      — casa lotada (16+ entidades com nomes colidindo) + 3 ações simultâneas

Recursos:
- Agrupado por system prompt para aproveitar o KV cache do llama-server.
- Sinônimos por extenso PT-BR integrados para zerar falsos negativos de TTS.
- Validação automática de ZERO vazamento contra eval v1, eval v2 e datasets de treino.
"""

import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_PATH = BASE_DIR / "data" / "eval_ha_ptbr_v3_hard_100.jsonl"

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

DENSE_VIRTUAL_HOME = """Você é um assistente de voz residencial em português brasileiro, natural e objetivo como a Alexa.
Responda SEMPRE em português brasileiro, de forma curta e direta para leitura em voz alta, sem markdown, emojis ou siglas.

Static Context: An overview of the areas and the devices in this smart home:
- names: Luz da sala, Lâmpada da sala
  domain: light
  areas: Sala
  state: on
- names: Abajur da sala
  domain: light
  areas: Sala
  state: off
- names: Spot da sala
  domain: light
  areas: Sala
  state: on
- names: Fita LED da sala
  domain: light
  areas: Sala
  state: off
- names: Luz da suíte, Lâmpada da suíte
  domain: light
  areas: Suíte
  state: off
- names: Luz do quarto de hóspedes
  domain: light
  areas: Quarto de hóspedes
  state: on
- names: Ar-condicionado da sala, Ar da sala
  domain: climate
  areas: Sala
  state: cool
- names: Ar-condicionado da suíte, Ar da suíte
  domain: climate
  areas: Suíte
  state: off
- names: Ar-condicionado do escritório, Ar do escritório
  domain: climate
  areas: Escritório
  state: cool
- names: Persiana da sala
  domain: cover
  areas: Sala
  state: open
- names: Blackout da suíte, Cortina da suíte
  domain: cover
  areas: Suíte
  state: closed
- names: TV da sala, Televisão da sala
  domain: media_player
  areas: Sala
  state: playing
- names: Som da sala, Caixa de som da sala
  domain: media_player
  areas: Sala
  state: paused
- names: Ventilador do quarto de hóspedes
  domain: fan
  areas: Quarto de hóspedes
  state: on
- names: Bomba da piscina
  domain: switch
  areas: Área externa
  state: off
- names: Tomada da cafeteira, Cafeteira
  domain: switch
  areas: Cozinha
  state: off
- names: Modo jantar
  domain: scene
  areas: Sala
  state: unknown
- names: Fechadura da entrada, Porta da frente
  domain: lock
  areas: Entrada
  state: unlocked"""


def tool_turn(call_id: str, name: str, args: dict, result: dict) -> list[dict]:
    return [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}
            ],
        },
        {
            "role": "tool",
            "tool_call_id": call_id,
            "name": name,
            "content": json.dumps(result, ensure_ascii=False),
        },
    ]


CASES = [
    # =========================================================================
    # 1. SELF_CORRECTION_CONFLICT (15 casos — casa real)
    # =========================================================================
    {"id": "sc_01", "category": "self_correction_conflict", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "Acende a luz do quarto, não, espera, apaga ela",
     "expected_tools": [{"name": "HassTurnOff", "forbid_device_class": True,
                         "args_any_of": {"name": ["Luz do quarto", "Lâmpada do quarto", "Luz"], "area": "Quarto"}}]},
    {"id": "sc_02", "category": "self_correction_conflict", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "Desliga a TV do quarto... quer dizer, liga a TV do quarto",
     "expected_tools": [{"name": "HassTurnOn", "forbid_device_class": True,
                         "args_any_of": {"name": ["TV do Quarto", "TV do quarto", "Televisão do quarto", "TV"]}}]},
    {"id": "sc_03", "category": "self_correction_conflict", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "Coloca a luz do quarto em azul, não, muda para vermelho com 30 por cento",
     "expected_tools": [{"name": "HassLightSet", "forbidden_args": ["temperature"],
                         "args_contains": {"color": "red", "brightness": 30},
                         "args_any_of": {"name": ["Luz do quarto", "Lâmpada do quarto", "Luz"], "area": "Quarto"}}]},
    {"id": "sc_04", "category": "self_correction_conflict", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "Liga a TV do quarto e apaga as arandelas... ah, deixa as arandelas quietas, só liga a TV",
     "expected_tools": [{"name": "HassTurnOn", "forbid_device_class": True,
                         "args_any_of": {"name": ["TV do Quarto", "TV do quarto", "Televisão do quarto", "TV"]}}]},
    {"id": "sc_05", "category": "self_correction_conflict", "system": REAL_HOME_SYSTEM,
     "user": "Muda a luz do quarto pra verde... não, cancela, deixa do jeito que está",
     "expected_tools": [], "max_words": 30, "answer_contains_any": ["tudo bem", "cancelad", "mant", "deix", "ok", "certo", "combinado", "nada"]},
    {"id": "sc_06", "category": "self_correction_conflict", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "Bota o brilho da luz do quarto em 80, opa falei errado, coloca em 25 por cento",
     "expected_tools": [{"name": "HassLightSet", "args_contains": {"brightness": 25},
                         "args_any_of": {"name": ["Luz do quarto", "Lâmpada do quarto", "Luz"], "area": "Quarto"}}]},
    {"id": "sc_07", "category": "self_correction_conflict", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "Desativa os alertas do interfone, não, ativa eles por favor",
     "expected_tools": [{"name": "HassTurnOn", "forbid_device_class": True,
                         "args_any_of": {"name": ["Interfone Alertas", "Alertas do interfone", "Interfone"]}}]},
    {"id": "sc_08", "category": "self_correction_conflict", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "Vê o tempo de hoje... na verdade quero saber de amanhã",
     "expected_tools": [{"name": "intent_script__ConsultarClimaAmanha", "args_contains": {}}]},
    {"id": "sc_09", "category": "self_correction_conflict", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "Como tá o mar hoje? Esquece hoje, me diz como vai estar amanhã",
     "expected_tools": [{"name": "intent_script__ConsultarMarAmanha", "args_contains": {}}]},
    {"id": "sc_10", "category": "self_correction_conflict", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "Apaga a luz do quarto... não, apaga a do quintal",
     "expected_tools": [{"name": "HassTurnOff", "forbid_device_class": True,
                         "args_any_of": {"name": ["Arandelas", "Luz do quintal", "Arandelas do quintal", "Luzes do quintal"], "area": "Quintal"}}]},
    {"id": "sc_11", "category": "self_correction_conflict", "system": REAL_HOME_SYSTEM,
     "user": "Desliga a TV do quarto e o interfone... ah não mexe em nada não, esquece",
     "expected_tools": [], "max_words": 30, "answer_contains_any": ["tudo bem", "cancelad", "mant", "deix", "ok", "certo", "combinado", "nada"]},
    {"id": "sc_12", "category": "self_correction_conflict", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "Deixa a luz do quarto roxa... melhor, coloca laranja em 60 por cento",
     "expected_tools": [{"name": "HassLightSet", "forbidden_args": ["temperature"],
                         "args_contains": {"color": "orange", "brightness": 60},
                         "args_any_of": {"name": ["Luz do quarto", "Lâmpada do quarto", "Luz"], "area": "Quarto"}}]},
    {"id": "sc_13", "category": "self_correction_conflict", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "Acende as arandelas do quintal e liga a luz do quarto, não, a do quarto deixa apagada, só acende o quintal",
     "expected_tools": [{"name": "HassTurnOn", "forbid_device_class": True,
                         "args_any_of": {"name": ["Arandelas", "Luz do quintal", "Arandelas do quintal", "Luzes do quintal"], "area": "Quintal"}}]},
    {"id": "sc_14", "category": "self_correction_conflict", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "Coloca a luz do quarto no amarelo, errei, bota no branco quente",
     "expected_tools": [{"name": "HassLightSet",
                         "args_any_of": {"color": ["warm white", "warm_white", "white"], "temperature": [2700, 3000, 2500]}}]},
    {"id": "sc_15", "category": "self_correction_conflict", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "Me diz a previsão de amanhã... não, vê se o mar hoje tá bom pra nadar",
     "expected_tools": [{"name": "intent_script__ConsultarMar", "args_contains": {}}]},

    # =========================================================================
    # 2. ADVERSARIAL_STT_SLANG (15 casos — casa real, STT bem sujo + gírias)
    # =========================================================================
    {"id": "stt_01", "category": "adversarial_stt_slang", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "bota a lus do qto bem fraquinha nuns 10 por cento",
     "expected_tools": [{"name": "HassLightSet", "args_contains": {"brightness": 10},
                         "args_any_of": {"name": ["Luz do quarto", "Lâmpada do quarto", "Luz"], "area": "Quarto"}}]},
    {"id": "stt_02", "category": "adversarial_stt_slang", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "joga o brilio da lampada do quarto no talo e mata a teve",
     "expected_tools": [
         {"name": "HassLightSet", "args_contains": {"brightness": 100},
          "args_any_of": {"name": ["Luz do quarto", "Lâmpada do quarto", "Luz"], "area": "Quarto"}},
         {"name": "HassTurnOff", "forbid_device_class": True,
          "args_any_of": {"name": ["TV do Quarto", "TV do quarto", "Televisão do quarto", "TV"]}},
     ]},
    {"id": "stt_03", "category": "adversarial_stt_slang", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "silencia os aviso do porteiro la na sala",
     "expected_tools": [{"name": "HassTurnOff", "forbid_device_class": True,
                         "args_any_of": {"name": ["Interfone Alertas", "Alertas do interfone", "Interfone"]}}]},
    {"id": "stt_04", "category": "adversarial_stt_slang", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "acende tudo do quintau e bota a lus do quarto roxo quarenta por cento",
     "expected_tools": [
         {"name": "HassTurnOn", "forbid_device_class": True,
          "args_any_of": {"name": ["Arandelas", "Luz do quintal", "Arandelas do quintal", "Luzes do quintal"], "area": "Quintal"}},
         {"name": "HassLightSet", "forbidden_args": ["temperature"], "args_contains": {"color": "purple", "brightness": 40},
          "args_any_of": {"name": ["Luz do quarto", "Lâmpada do quarto", "Luz"], "area": "Quarto"}},
     ]},
    {"id": "stt_05", "category": "adversarial_stt_slang", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "liga a tele do qto e ativa os alerta do interfon",
     "expected_tools": [
         {"name": "HassTurnOn", "forbid_device_class": True,
          "args_any_of": {"name": ["TV do Quarto", "TV do quarto", "Televisão do quarto", "TV"]}},
         {"name": "HassTurnOn", "forbid_device_class": True,
          "args_any_of": {"name": ["Interfone Alertas", "Alertas do interfone", "Interfone"]}},
     ]},
    {"id": "stt_06", "category": "adversarial_stt_slang", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "poe a lampada do quarto azulzinho com brilio quinze por cento",
     "expected_tools": [{"name": "HassLightSet", "forbidden_args": ["temperature"],
                         "args_contains": {"color": "blue", "brightness": 15},
                         "args_any_of": {"name": ["Luz do quarto", "Lâmpada do quarto", "Luz"], "area": "Quarto"}}]},
    {"id": "stt_07", "category": "adversarial_stt_slang", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "da uma olhada se vai cai agua hoje aqui em vila velia",
     "expected_tools": [{"name": "intent_script__ConsultarClima", "args_contains": {}}]},
    {"id": "stt_08", "category": "adversarial_stt_slang", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "ve se a praia da ponta da fruta ta de boa pra da um mergulio amanha",
     "expected_tools": [{"name": "intent_script__ConsultarMarAmanha", "args_contains": {}}]},
    {"id": "stt_09", "category": "adversarial_stt_slang", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "apaga as arandela la fora e desliga a luzinha do quarto",
     "expected_tools": [
         {"name": "HassTurnOff", "forbid_device_class": True,
          "args_any_of": {"name": ["Arandelas", "Luz do quintal", "Arandelas do quintal", "Luzes do quintal"], "area": "Quintal"}},
         {"name": "HassTurnOff", "forbid_device_class": True,
          "args_any_of": {"name": ["Luz do quarto", "Lâmpada do quarto", "Luz"], "area": "Quarto"}},
     ]},
    {"id": "stt_10", "category": "adversarial_stt_slang", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "coloca a lus do qto no rosa choque metade do brilio",
     "expected_tools": [{"name": "HassLightSet", "forbidden_args": ["temperature"],
                         "args_contains": {"color": "pink", "brightness": 50},
                         "args_any_of": {"name": ["Luz do quarto", "Lâmpada do quarto", "Luz"], "area": "Quarto"}}]},
    {"id": "stt_11", "category": "adversarial_stt_slang", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "que ora sao ai parceiro",
     "expected_tools": [{"name": "GetDateTime", "args_contains": {}}]},
    {"id": "stt_12", "category": "adversarial_stt_slang", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "desliga tudo do quarto a lus e a teve de uma ves",
     "expected_tools": [
         {"name": "HassTurnOff", "forbid_device_class": True,
          "args_any_of": {"name": ["Luz do quarto", "Lâmpada do quarto", "Luz"], "area": "Quarto"}},
         {"name": "HassTurnOff", "forbid_device_class": True,
          "args_any_of": {"name": ["TV do Quarto", "TV do quarto", "Televisão do quarto", "TV"]}},
     ]},
    {"id": "stt_13", "category": "adversarial_stt_slang", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "muda a cor do quarto pra amarelinho brilho trinta e cinco",
     "expected_tools": [{"name": "HassLightSet", "forbidden_args": ["temperature"],
                         "args_contains": {"color": "yellow", "brightness": 35},
                         "args_any_of": {"name": ["Luz do quarto", "Lâmpada do quarto", "Luz"], "area": "Quarto"}}]},
    {"id": "stt_14", "category": "adversarial_stt_slang", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "ve o tempo de amanha e tbm como ta o mar agora",
     "expected_tools": [
         {"name": "intent_script__ConsultarClimaAmanha", "args_contains": {}},
         {"name": "intent_script__ConsultarMar", "args_contains": {}},
     ]},
    {"id": "stt_15", "category": "adversarial_stt_slang", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "deixa a lampada do quarto no verde limao com 85 por cento",
     "expected_tools": [{"name": "HassLightSet", "forbidden_args": ["temperature"],
                         "args_contains": {"color": "green", "brightness": 85},
                         "args_any_of": {"name": ["Luz do quarto", "Lâmpada do quarto", "Luz"], "area": "Quarto"}}]},

    # =========================================================================
    # 3. WHEN2CALL_TRAPS_PARTIAL (15 casos — casa real, armadilhas + híbridos)
    # =========================================================================
    {"id": "tr_01", "category": "when2call_traps_partial", "system": REAL_HOME_SYSTEM,
     "user": "Acende a luz da sala",
     "expected_tools": [], "max_words": 35, "answer_contains_any": ["nao", "encontr", "exist", "cadastrad", "disponivel"]},
    {"id": "tr_02", "category": "when2call_traps_partial", "system": REAL_HOME_SYSTEM,
     "user": "Desliga a TV da sala",
     "expected_tools": [], "max_words": 35, "answer_contains_any": ["nao", "quarto", "encontr", "exist", "disponivel"]},
    {"id": "tr_03", "category": "when2call_traps_partial", "system": REAL_HOME_SYSTEM,
     "user": "Abre o portão do quintal",
     "expected_tools": [], "max_words": 35, "answer_contains_any": ["nao", "encontr", "exist", "portao", "disponivel"]},
    {"id": "tr_04", "category": "when2call_traps_partial", "system": REAL_HOME_SYSTEM,
     "user": "Se eu desligar a luz do quarto agora, o interfone continua funcionando?",
     "expected_tools": [], "max_words": 45, "answer_contains_any": ["sim", "continu", "independente", "funciona", "nao afeta"]},
    {"id": "tr_05", "category": "when2call_traps_partial", "system": REAL_HOME_SYSTEM,
     "user": "O que acontece se eu desativar os alertas do interfone?",
     "expected_tools": [], "max_words": 45, "answer_contains_any": ["alert", "notific", "aviso", "receb", "interfone", "desativ"]},
    {"id": "tr_06", "category": "when2call_traps_partial", "system": REAL_HOME_SYSTEM,
     "user": "Eu tinha pedido pro meu irmão apagar a luz do quarto ontem, mas ele esqueceu",
     "expected_tools": [], "max_words": 40, "answer_contains_any": ["quer", "desej", "posso", "apag", "verific", "entend"]},
    {"id": "tr_07", "category": "when2call_traps_partial", "system": REAL_HOME_SYSTEM,
     "user": "Não mexe nas arandelas do quintal nem na TV do quarto",
     "expected_tools": [], "max_words": 30, "answer_contains_any": ["tudo bem", "nao vou", "mant", "deix", "combinado", "ok", "certo"]},
    {"id": "tr_08", "category": "when2call_traps_partial", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "Será que eu deixei a luz do quarto acesa?",
     "expected_tools": [{"name_any_of": ["HassGetState", "GetLiveContext"]}]},
    {"id": "tr_09", "category": "when2call_traps_partial", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "Confere se as arandelas do quintal ficaram ligadas",
     "expected_tools": [{"name_any_of": ["HassGetState", "GetLiveContext"]}]},
    {"id": "tr_10", "category": "when2call_traps_partial", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "Apaga a luz do quarto e fecha a cortina do quarto",
     "expected_tools": [{"name": "HassTurnOff", "forbid_device_class": True,
                         "args_any_of": {"name": ["Luz do quarto", "Lâmpada do quarto", "Luz"], "area": "Quarto"}}]},
    {"id": "tr_11", "category": "when2call_traps_partial", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "Liga a TV do quarto e bota o ar-condicionado em 21 graus",
     "expected_tools": [{"name": "HassTurnOn", "forbid_device_class": True,
                         "args_any_of": {"name": ["TV do Quarto", "TV do quarto", "Televisão do quarto", "TV"]}}]},
    {"id": "tr_12", "category": "when2call_traps_partial", "system": REAL_HOME_SYSTEM,
     "user": "Coloca o volume da TV do quarto em 50",
     "expected_tools": [], "max_words": 40, "answer_contains_any": ["nao", "interruptor", "switch", "ligar", "desligar", "volume", "suport"]},
    {"id": "tr_13", "category": "when2call_traps_partial", "system": REAL_HOME_SYSTEM,
     "user": "Liga a airfryer da cozinha",
     "expected_tools": [], "max_words": 35, "answer_contains_any": ["nao", "encontr", "exist", "airfryer", "fritadeira", "disponivel"]},
    {"id": "tr_14", "category": "when2call_traps_partial", "system": REAL_HOME_SYSTEM,
     "user": "Pausa a música na sala",
     "expected_tools": [], "max_words": 35, "answer_contains_any": ["nao", "encontr", "exist", "musica", "som", "disponivel"]},
    {"id": "tr_15", "category": "when2call_traps_partial", "system": REAL_HOME_SYSTEM,
     "user": "Qual é a cor favorita das pessoas que gostam de dormir bem?",
     "expected_tools": [], "max_words": 50, "answer_contains_any": ["azul", "suave", "quente", "escur", "relax", "calma", "cor"]},

    # =========================================================================
    # 4. DENSE_JSON_GROUNDING (15 casos — casa real, JSON denso + comparação)
    # =========================================================================
    {"id": "dg_01", "category": "dense_json_grounding", "system": REAL_HOME_SYSTEM,
     "messages": [
         {"role": "user", "content": "Qual dia vai chover mais, hoje ou amanhã?"},
         {
             "role": "assistant", "content": "",
             "tool_calls": [
                 {"id": "c1", "type": "function", "function": {"name": "intent_script__ConsultarClima", "arguments": "{}"}},
                 {"id": "c2", "type": "function", "function": {"name": "intent_script__ConsultarClimaAmanha", "arguments": "{}"}},
             ],
         },
         {"role": "tool", "tool_call_id": "c1", "name": "intent_script__ConsultarClima",
          "content": json.dumps({"temperatura_atual": "27 °C", "prob_chuva": "35%", "volume_chuva": "4.2 mm"}, ensure_ascii=False)},
         {"role": "tool", "tool_call_id": "c2", "name": "intent_script__ConsultarClimaAmanha",
          "content": json.dumps({"maxima": "24 °C", "prob_chuva": "90%", "volume_chuva": "28.5 mm", "alerta_inmet": "Laranja"}, ensure_ascii=False)},
     ],
     "expected_tools": [], "max_words": 60,
     "answer_contains_all_groups": [["amanha"], ["90", "noventa"], ["28,5", "28.5", "28 virgula 5", "vinte e oito virgula cinco"]]},
    {"id": "dg_02", "category": "dense_json_grounding", "system": REAL_HOME_SYSTEM,
     "messages": [
         {"role": "user", "content": "O mar tá melhor hoje ou amanhã pra nadar?"},
         {
             "role": "assistant", "content": "",
             "tool_calls": [
                 {"id": "c1", "type": "function", "function": {"name": "intent_script__ConsultarMar", "arguments": "{}"}},
                 {"id": "c2", "type": "function", "function": {"name": "intent_script__ConsultarMarAmanha", "arguments": "{}"}},
             ],
         },
         {"role": "tool", "tool_call_id": "c1", "name": "intent_script__ConsultarMar",
          "content": json.dumps({"ondas": "0.4 m", "vento": "9 km/h", "classificacao": "Excelente para natação"}, ensure_ascii=False)},
         {"role": "tool", "tool_call_id": "c2", "name": "intent_script__ConsultarMarAmanha",
          "content": json.dumps({"ondas": "2.1 m", "vento": "38 km/h", "classificacao": "Perigoso - não recomendado"}, ensure_ascii=False)},
     ],
     "expected_tools": [], "max_words": 60,
     "answer_contains_all_groups": [["hoje"], ["0,4", "0.4", "0 virgula 4", "40 centimetros", "quarenta centimetros", "zero virgula quatro"], ["2,1", "2.1", "2 virgula 1", "dois virgula um", "2 metros e 10", "dois metros e dez"]]},
    {"id": "dg_03", "category": "dense_json_grounding", "system": REAL_HOME_SYSTEM,
     "messages": [
         {"role": "user", "content": "Quanto de chuva vai cair amanhã e tem algum alerta?"},
         *tool_turn("c1", "intent_script__ConsultarClimaAmanha", {},
                    {"maxima": "25 °C", "minima": "20 °C", "prob_chuva": "80%", "volume_chuva": "22.4 mm", "alerta_inmet": "Perigo Potencial - Amarelo"}),
     ],
     "expected_tools": [], "max_words": 55,
     "answer_contains_all_groups": [["22,4", "22.4", "22 virgula 4", "vinte e dois virgula quatro"], ["amarelo", "perigo potencial", "alerta"]]},
    {"id": "dg_04", "category": "dense_json_grounding", "system": REAL_HOME_SYSTEM,
     "messages": [
         {"role": "user", "content": "Preciso levar guarda-chuva hoje?"},
         *tool_turn("c1", "intent_script__ConsultarClima", {},
                    {"temperatura_atual": "26 °C", "prob_chuva": "85%", "volume_chuva": "15 mm", "vento": "20 km/h", "alertas_inmet": "nenhum"}),
     ],
     "expected_tools": [], "max_words": 50,
     "answer_contains_all_groups": [["sim", "recomendo", "vale a pena", "melhor levar", "leve"], ["85", "oitenta e cinco"], ["15", "quinze"]]},
    {"id": "dg_05", "category": "dense_json_grounding", "system": REAL_HOME_SYSTEM,
     "messages": [
         {"role": "user", "content": "Só me fala a temperatura atual e a velocidade do vento agora"},
         *tool_turn("c1", "intent_script__ConsultarClima", {},
                    {"temperatura_atual": "31 °C", "sensacao_termica": "34 °C", "maxima": "33 °C", "minima": "24 °C", "prob_chuva": "10%", "vento": "18 km/h"}),
     ],
     "expected_tools": [], "max_words": 35,
     "answer_contains_all_groups": [["31", "trinta e um"], ["18", "dezoito"], ["quilometros por hora"]]},
    {"id": "dg_06", "category": "dense_json_grounding", "system": REAL_HOME_SYSTEM,
     "messages": [
         {"role": "user", "content": "Qual a sensação térmica hoje?"},
         *tool_turn("c1", "intent_script__ConsultarClima", {},
                    {"temperatura_atual": "30 °C", "sensacao_termica": "36 °C", "umidade": "78%", "vento": "12 km/h"}),
     ],
     "expected_tools": [], "max_words": 35,
     "answer_contains_all_groups": [["36", "trinta e seis"]]},
    {"id": "dg_07", "category": "dense_json_grounding", "system": REAL_HOME_SYSTEM,
     "messages": [
         {"role": "user", "content": "Tem alguma coisa ligada fora do quarto?"},
         *tool_turn("c1", "GetLiveContext", {}, {
             "Luz do quarto (Quarto)": "on (70%)",
             "TV do Quarto (Quarto)": "on",
             "Arandelas (Quintal)": "on",
             "Interfone Alertas (Sala de estar)": "off",
         }),
     ],
     "expected_tools": [], "max_words": 45,
     "answer_contains_all_groups": [["arandelas", "quintal"]]},
    {"id": "dg_08", "category": "dense_json_grounding", "system": REAL_HOME_SYSTEM,
     "messages": [
         {"role": "user", "content": "Qual o brilho atual da luz do quarto?"},
         *tool_turn("c1", "HassGetState", {"name": "Luz do quarto", "domain": ["light"]},
                    {"name": "Luz do quarto", "state": "on", "brightness_pct": 33, "color": "blue"}),
     ],
     "expected_tools": [], "max_words": 30,
     "answer_contains_all_groups": [["33", "trinta e tres"], ["por cento"]]},
    {"id": "dg_09", "category": "dense_json_grounding", "system": REAL_HOME_SYSTEM,
     "messages": [
         {"role": "user", "content": "Que dia da semana é hoje e que horas são?"},
         *tool_turn("c1", "GetDateTime", {}, {"date": "2026-12-30", "time": "08:15", "weekday": "quarta-feira"}),
     ],
     "expected_tools": [], "max_words": 35,
     "answer_contains_all_groups": [["quarta"], ["8", "oito"], ["15", "quinze"]]},
    {"id": "dg_10", "category": "dense_json_grounding", "system": REAL_HOME_SYSTEM,
     "messages": [
         {"role": "user", "content": "Vai fazer muito calor amanhã?"},
         *tool_turn("c1", "intent_script__ConsultarClimaAmanha", {},
                    {"maxima": "37 °C", "minima": "26 °C", "prob_chuva": "5%", "volume_chuva": "0 mm", "alerta_inmet": "Onda de Calor"}),
     ],
     "expected_tools": [], "max_words": 50,
     "answer_contains_all_groups": [["sim", "calor", "quente"], ["37", "trinta e sete"], ["onda de calor", "alerta"]]},
    {"id": "dg_11", "category": "dense_json_grounding", "system": REAL_HOME_SYSTEM,
     "messages": [
         {"role": "user", "content": "Tá tudo desligado na casa?"},
         *tool_turn("c1", "GetLiveContext", {}, {
             "Luz do quarto": "off",
             "TV do Quarto": "off",
             "Arandelas": "off",
             "Interfone Alertas": "on",
         }),
     ],
     "expected_tools": [], "max_words": 45,
     "answer_contains_all_groups": [["nao", "quase", "apenas", "so"], ["interfone"]]},
    {"id": "dg_12", "category": "dense_json_grounding", "system": REAL_HOME_SYSTEM,
     "messages": [
         {"role": "user", "content": "As ondas na Ponta da Fruta estão acima de 1 metro hoje?"},
         *tool_turn("c1", "intent_script__ConsultarMar", {},
                    {"ondas": "0.6 m", "vento": "14 km/h", "classificacao": "Bom para natação"}),
     ],
     "expected_tools": [], "max_words": 45,
     "answer_contains_all_groups": [["nao"], ["0,6", "0.6", "0 virgula 6", "60 centimetros", "sessenta centimetros", "zero virgula seis"]]},
    {"id": "dg_13", "category": "dense_json_grounding", "system": REAL_HOME_SYSTEM,
     "messages": [
         {"role": "user", "content": "Resumo rápido do tempo hoje, incluindo chuva em milímetros"},
         *tool_turn("c1", "intent_script__ConsultarClima", {},
                    {"temperatura_atual": "25 °C", "maxima": "27 °C", "minima": "21 °C", "prob_chuva": "65%", "volume_chuva": "9.5 mm"}),
     ],
     "expected_tools": [], "max_words": 55,
     "answer_contains_all_groups": [["25", "vinte e cinco"], ["65", "sessenta e cinco"], ["9,5", "9.5", "9 virgula 5", "nove virgula cinco", "nove e meio"]]},
    {"id": "dg_14", "category": "dense_json_grounding", "system": REAL_HOME_SYSTEM,
     "messages": [
         {"role": "user", "content": "Tem alerta do INMET pra amanhã?"},
         *tool_turn("c1", "intent_script__ConsultarClimaAmanha", {},
                    {"maxima": "29 °C", "minima": "22 °C", "prob_chuva": "10%", "volume_chuva": "0 mm", "alerta_inmet": "Nenhum alerta ativo"}),
     ],
     "expected_tools": [], "max_words": 35,
     "answer_contains_any": ["nao", "nenhum alerta", "sem alerta"]},
    {"id": "dg_15", "category": "dense_json_grounding", "system": REAL_HOME_SYSTEM,
     "messages": [
         {"role": "user", "content": "Qual a diferença entre a máxima e a mínima de hoje?"},
         *tool_turn("c1", "intent_script__ConsultarClima", {},
                    {"temperatura_atual": "28 °C", "maxima": "32 °C", "minima": "22 °C", "prob_chuva": "15%"}),
     ],
     "expected_tools": [], "max_words": 45,
     "answer_contains_all_groups": [["10", "dez"]]},

    # =========================================================================
    # 5. CLOUD_VS_LOCAL_ROUTING (10 casos — casa real, fronteira nuvem vs local)
    # =========================================================================
    {"id": "cl_01", "category": "cloud_vs_local_routing", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "Consulta no Gemini como funciona um inversor solar híbrido",
     "expected_tools": [{"name": "script__consultar_ia_nuvem", "args_contains": {"pergunta": "inversor"}}]},
    {"id": "cl_02", "category": "cloud_vs_local_routing", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "Pesquisa na nuvem a receita tradicional de pão de queijo mineiro",
     "expected_tools": [{"name": "script__consultar_ia_nuvem", "args_contains": {"pergunta": "pão de queijo"}}]},
    {"id": "cl_03", "category": "cloud_vs_local_routing", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "Pergunta pro Gemini qual a diferença entre protocolo Zigbee e Matter",
     "expected_tools": [{"name": "script__consultar_ia_nuvem", "args_contains": {"pergunta": "Zigbee"}}]},
    {"id": "cl_04", "category": "cloud_vs_local_routing", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "Usa a nuvem para explicar em resumo o que é computação quântica",
     "expected_tools": [{"name": "script__consultar_ia_nuvem", "args_contains": {"pergunta": "quântica"}}]},
    {"id": "cl_05", "category": "cloud_vs_local_routing", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "Como está a previsão do tempo hoje em Vila Velha? Não precisa ir no Gemini",
     "expected_tools": [{"name": "intent_script__ConsultarClima", "args_contains": {}}]},
    {"id": "cl_06", "category": "cloud_vs_local_routing", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "user": "Vê se o mar na Ponta da Fruta está calmo agora",
     "expected_tools": [{"name": "intent_script__ConsultarMar", "args_contains": {}}]},
    {"id": "cl_07", "category": "cloud_vs_local_routing", "system": REAL_HOME_SYSTEM,
     "user": "Qual é a capital do Canadá?",
     "expected_tools": [], "max_words": 25, "answer_contains_any": ["ottawa"]},
    {"id": "cl_08", "category": "cloud_vs_local_routing", "system": REAL_HOME_SYSTEM,
     "user": "Quanto é 25 por cento de 400?",
     "expected_tools": [], "max_words": 25, "answer_contains_any": ["100", "cem"]},
    {"id": "cl_09", "category": "cloud_vs_local_routing", "system": REAL_HOME_SYSTEM,
     "user": "Quantos segundos tem três minutos?",
     "expected_tools": [], "max_words": 25, "answer_contains_any": ["180", "cento e oitenta"]},
    {"id": "cl_10", "category": "cloud_vs_local_routing", "system": REAL_HOME_SYSTEM,
     "user": "Me explica em uma frase simples o que é DNS",
     "expected_tools": [], "max_words": 45, "answer_contains_any": ["dominio", "ip", "endereco", "traduz", "nome"]},

    # =========================================================================
    # 6. DEEP_MULTITURN_REASONING (15 casos — 3-4 turnos, pronomes + conta mental)
    # =========================================================================
    # 6a) 5 casos na casa real
    {"id": "dm_01", "category": "deep_multiturn_reasoning", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "messages": [
         {"role": "user", "content": "Acende a luz do quarto"},
         *tool_turn("c1", "HassTurnOn", {"name": "Luz do quarto", "area": "Quarto", "domain": ["light"]}, {"success": True}),
         {"role": "assistant", "content": "Luz do quarto acesa."},
         {"role": "user", "content": "Agora liga a TV do quarto também"},
         *tool_turn("c2", "HassTurnOn", {"name": "TV do Quarto", "area": "Quarto", "domain": ["switch"]}, {"success": True}),
         {"role": "assistant", "content": "Televisão do quarto ligada."},
         {"role": "user", "content": "Abaixa o brilho daquela primeira pra 20 por cento"},
     ],
     "expected_tools": [{"name": "HassLightSet", "args_contains": {"brightness": 20},
                         "args_any_of": {"name": ["Luz do quarto", "Lâmpada do quarto", "Luz"], "area": "Quarto"}}]},
    {"id": "dm_02", "category": "deep_multiturn_reasoning", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "messages": [
         {"role": "user", "content": "Coloca a luz do quarto em 40 por cento"},
         *tool_turn("c1", "HassLightSet", {"name": "Luz do quarto", "area": "Quarto", "brightness": 40}, {"success": True}),
         {"role": "assistant", "content": "Brilho da luz do quarto ajustado para 40 por cento."},
         {"role": "user", "content": "Aumenta mais 20 por cento nela"},
     ],
     "expected_tools": [{"name": "HassLightSet", "args_contains": {"brightness": 60},
                         "args_any_of": {"name": ["Luz do quarto", "Lâmpada do quarto", "Luz"], "area": "Quarto"}}]},
    {"id": "dm_03", "category": "deep_multiturn_reasoning", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "messages": [
         {"role": "user", "content": "Como está o tempo hoje?"},
         *tool_turn("c1", "intent_script__ConsultarClima", {}, {"temperatura_atual": "29 °C", "prob_chuva": "10%"}),
         {"role": "assistant", "content": "Hoje faz 29 graus com 10 por cento de chance de chuva."},
         {"role": "user", "content": "E para amanhã, como fica a previsão?"},
     ],
     "expected_tools": [{"name": "intent_script__ConsultarClimaAmanha", "args_contains": {}}]},
    {"id": "dm_04", "category": "deep_multiturn_reasoning", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "messages": [
         {"role": "user", "content": "Acende as arandelas do quintal"},
         *tool_turn("c1", "HassTurnOn", {"name": "Arandelas", "area": "Quintal", "domain": ["light"]}, {"success": True}),
         {"role": "assistant", "content": "Arandelas do quintal acesas."},
         {"role": "user", "content": "Desativa os alertas do interfone"},
         *tool_turn("c2", "HassTurnOff", {"name": "Interfone Alertas", "area": "Sala de estar", "domain": ["switch"]}, {"success": True}),
         {"role": "assistant", "content": "Alertas do interfone desativados."},
         {"role": "user", "content": "Agora desfaz as duas coisas"},
     ],
     "expected_tools": [
         {"name": "HassTurnOff", "forbid_device_class": True,
          "args_any_of": {"name": ["Arandelas", "Luz do quintal", "Arandelas do quintal", "Luzes do quintal"], "area": "Quintal"}},
         {"name": "HassTurnOn", "forbid_device_class": True,
          "args_any_of": {"name": ["Interfone Alertas", "Alertas do interfone", "Interfone"]}},
     ]},
    {"id": "dm_05", "category": "deep_multiturn_reasoning", "system": REAL_HOME_SYSTEM, "strict_count": True,
     "messages": [
         {"role": "user", "content": "Deixa a luz do quarto em 70 por cento"},
         *tool_turn("c1", "HassLightSet", {"name": "Luz do quarto", "area": "Quarto", "brightness": 70}, {"success": True}),
         {"role": "assistant", "content": "Luz do quarto em 70 por cento."},
         {"role": "user", "content": "Diminui 30 por cento"},
     ],
     "expected_tools": [{"name": "HassLightSet", "args_contains": {"brightness": 40},
                         "args_any_of": {"name": ["Luz do quarto", "Lâmpada do quarto", "Luz"], "area": "Quarto"}}]},

    # 6b) 10 casos na casa virtual densa
    {"id": "dm_06", "category": "deep_multiturn_reasoning", "system": DENSE_VIRTUAL_HOME, "strict_count": True,
     "messages": [
         {"role": "user", "content": "Coloca o ar-condicionado da suíte em 22 graus"},
         *tool_turn("c1", "HassClimateSetTemperature", {"name": "Ar-condicionado da suíte", "area": "Suíte", "temperature": 22}, {"success": True}),
         {"role": "assistant", "content": "Ar-condicionado da suíte ajustado para 22 graus."},
         {"role": "user", "content": "E o da sala em 20"},
         *tool_turn("c2", "HassClimateSetTemperature", {"name": "Ar-condicionado da sala", "area": "Sala", "temperature": 20}, {"success": True}),
         {"role": "assistant", "content": "Ar-condicionado da sala ajustado para 20 graus."},
         {"role": "user", "content": "Sobe 2 graus no da suíte"},
     ],
     "expected_tools": [{"name": "HassClimateSetTemperature", "args_contains": {"temperature": 24},
                         "args_any_of": {"name": ["Ar-condicionado da suíte", "Ar da suíte"], "area": "Suíte"}}]},
    {"id": "dm_07", "category": "deep_multiturn_reasoning", "system": DENSE_VIRTUAL_HOME, "strict_count": True,
     "messages": [
         {"role": "user", "content": "Coloca o ar-condicionado do escritório em 24 graus"},
         *tool_turn("c1", "HassClimateSetTemperature", {"name": "Ar-condicionado do escritório", "area": "Escritório", "temperature": 24}, {"success": True}),
         {"role": "assistant", "content": "Ar do escritório ajustado para 24 graus."},
         {"role": "user", "content": "Abaixa 3 graus nele"},
     ],
     "expected_tools": [{"name": "HassClimateSetTemperature", "args_contains": {"temperature": 21},
                         "args_any_of": {"name": ["Ar-condicionado do escritório", "Ar do escritório"], "area": "Escritório"}}]},
    {"id": "dm_08", "category": "deep_multiturn_reasoning", "system": DENSE_VIRTUAL_HOME, "strict_count": True,
     "messages": [
         {"role": "user", "content": "Dá play no som da sala"},
         *tool_turn("c1", "HassMediaUnpause", {"name": "Som da sala", "area": "Sala"}, {"success": True}),
         {"role": "assistant", "content": "Som da sala retomado."},
         {"role": "user", "content": "Coloca o volume em 60"},
         *tool_turn("c2", "HassSetVolume", {"name": "Som da sala", "area": "Sala", "volume_level": 60}, {"success": True}),
         {"role": "assistant", "content": "Volume do som da sala em 60."},
         {"role": "user", "content": "Pausa ele e acende o abajur da sala"},
     ],
     "expected_tools": [
         {"name": "HassMediaPause", "args_any_of": {"name": ["Som da sala", "Caixa de som da sala"], "area": "Sala"}},
         {"name": "HassTurnOn", "forbid_device_class": True, "args_contains": {"name": "Abajur da sala"}},
     ]},
    {"id": "dm_09", "category": "deep_multiturn_reasoning", "system": DENSE_VIRTUAL_HOME, "strict_count": True,
     "messages": [
         {"role": "user", "content": "Abre o blackout da suíte em 40 por cento"},
         *tool_turn("c1", "HassSetPosition", {"name": "Blackout da suíte", "area": "Suíte", "position": 40}, {"success": True}),
         {"role": "assistant", "content": "Blackout da suíte em 40 por cento."},
         {"role": "user", "content": "Abre mais 30 por cento"},
     ],
     "expected_tools": [{"name": "HassSetPosition", "args_contains": {"position": 70},
                         "args_any_of": {"name": ["Blackout da suíte", "Cortina da suíte"], "area": "Suíte"}}]},
    {"id": "dm_10", "category": "deep_multiturn_reasoning", "system": DENSE_VIRTUAL_HOME, "strict_count": True,
     "messages": [
         {"role": "user", "content": "Coloca o ventilador do quarto de hóspedes em 50 por cento"},
         *tool_turn("c1", "HassFanSetSpeed", {"name": "Ventilador do quarto de hóspedes", "area": "Quarto de hóspedes", "percentage": 50}, {"success": True}),
         {"role": "assistant", "content": "Ventilador do quarto de hóspedes em 50 por cento."},
         {"role": "user", "content": "Aumenta para o máximo"},
     ],
     "expected_tools": [{"name": "HassFanSetSpeed", "args_contains": {"percentage": 100},
                         "args_any_of": {"name": "Ventilador do quarto de hóspedes", "area": "Quarto de hóspedes"}}]},
    {"id": "dm_11", "category": "deep_multiturn_reasoning", "system": DENSE_VIRTUAL_HOME, "strict_count": True,
     "messages": [
         {"role": "user", "content": "Acende a fita LED da sala em azul"},
         *tool_turn("c1", "HassLightSet", {"name": "Fita LED da sala", "area": "Sala", "color": "blue"}, {"success": True}),
         {"role": "assistant", "content": "Fita LED da sala ajustada para azul."},
         {"role": "user", "content": "Agora acende o abajur da sala também"},
         *tool_turn("c2", "HassTurnOn", {"name": "Abajur da sala", "area": "Sala", "domain": ["light"]}, {"success": True}),
         {"role": "assistant", "content": "Abajur da sala aceso."},
         {"role": "user", "content": "Desliga só a fita LED"},
     ],
     "expected_tools": [{"name": "HassTurnOff", "forbid_device_class": True, "args_contains": {"name": "Fita LED da sala"}}]},
    {"id": "dm_12", "category": "deep_multiturn_reasoning", "system": DENSE_VIRTUAL_HOME, "strict_count": True,
     "messages": [
         {"role": "user", "content": "Pausa a TV da sala"},
         *tool_turn("c1", "HassMediaPause", {"name": "TV da sala", "area": "Sala"}, {"success": True}),
         {"role": "assistant", "content": "Televisão da sala pausada."},
         {"role": "user", "content": "Pode despausar e coloca o volume dela em 35"},
     ],
     "expected_tools": [
         {"name": "HassMediaUnpause", "args_any_of": {"name": ["TV da sala", "Televisão da sala"], "area": "Sala"}},
         {"name": "HassSetVolume", "args_contains": {"volume_level": 35},
          "args_any_of": {"name": ["TV da sala", "Televisão da sala"], "area": "Sala"}},
     ]},
    {"id": "dm_13", "category": "deep_multiturn_reasoning", "system": DENSE_VIRTUAL_HOME, "strict_count": True,
     "messages": [
         {"role": "user", "content": "Liga a bomba da piscina"},
         *tool_turn("c1", "HassTurnOn", {"name": "Bomba da piscina", "area": "Área externa", "domain": ["switch"]}, {"success": True}),
         {"role": "assistant", "content": "Bomba da piscina ligada."},
         {"role": "user", "content": "E liga a cafeteira"},
         *tool_turn("c2", "HassTurnOn", {"name": "Tomada da cafeteira", "area": "Cozinha", "domain": ["switch"]}, {"success": True}),
         {"role": "assistant", "content": "Cafeteira ligada."},
         {"role": "user", "content": "Desliga a primeira que eu pedi"},
     ],
     "expected_tools": [{"name": "HassTurnOff", "forbid_device_class": True,
                         "args_any_of": {"name": "Bomba da piscina", "area": "Área externa"}}]},
    {"id": "dm_14", "category": "deep_multiturn_reasoning", "system": DENSE_VIRTUAL_HOME, "strict_count": True,
     "messages": [
         {"role": "user", "content": "Fecha a persiana da sala pela metade"},
         *tool_turn("c1", "HassSetPosition", {"name": "Persiana da sala", "area": "Sala", "position": 50}, {"success": True}),
         {"role": "assistant", "content": "Persiana da sala em 50 por cento."},
         {"role": "user", "content": "Fecha toda agora"},
     ],
     "expected_tools": [{"name": "HassSetPosition", "args_contains": {"position": 0},
                         "args_any_of": {"name": "Persiana da sala", "area": "Sala"}}]},
    {"id": "dm_15", "category": "deep_multiturn_reasoning", "system": DENSE_VIRTUAL_HOME, "strict_count": True,
     "messages": [
         {"role": "user", "content": "Apaga a luz do quarto de hóspedes"},
         *tool_turn("c1", "HassTurnOff", {"name": "Luz do quarto de hóspedes", "area": "Quarto de hóspedes", "domain": ["light"]}, {"success": True}),
         {"role": "assistant", "content": "Luz do quarto de hóspedes apagada."},
         {"role": "user", "content": "Desliga o ventilador de lá também"},
     ],
     "expected_tools": [{"name": "HassTurnOff", "forbid_device_class": True,
                         "args_any_of": {"name": "Ventilador do quarto de hóspedes", "area": "Quarto de hóspedes"}}]},

    # =========================================================================
    # 7. COMPLEX_VIRTUAL_HOME (15 casos — casa lotada, nomes colidindo + 3 ações)
    # =========================================================================
    {"id": "cv_01", "category": "complex_virtual_home", "system": DENSE_VIRTUAL_HOME, "strict_count": True,
     "user": "Apaga o spot da sala, acende o abajur da sala e coloca a fita LED da sala em roxo com 50 por cento",
     "expected_tools": [
         {"name": "HassTurnOff", "forbid_device_class": True, "args_contains": {"name": "Spot da sala"}},
         {"name": "HassTurnOn", "forbid_device_class": True, "args_contains": {"name": "Abajur da sala"}},
         {"name": "HassLightSet", "forbidden_args": ["temperature"], "args_contains": {"name": "Fita LED da sala", "color": "purple", "brightness": 50}},
     ]},
    {"id": "cv_02", "category": "complex_virtual_home", "system": DENSE_VIRTUAL_HOME, "strict_count": True,
     "user": "Coloca o ar da suíte em 21 graus, fecha o blackout da suíte todo e apaga a luz da suíte",
     "expected_tools": [
         {"name": "HassClimateSetTemperature", "args_contains": {"temperature": 21},
          "args_any_of": {"name": ["Ar-condicionado da suíte", "Ar da suíte"], "area": "Suíte"}},
         {"name": "HassSetPosition", "args_contains": {"position": 0},
          "args_any_of": {"name": ["Blackout da suíte", "Cortina da suíte"], "area": "Suíte"}},
         {"name": "HassTurnOff", "forbid_device_class": True,
          "args_any_of": {"name": ["Luz da suíte", "Lâmpada da suíte"], "area": "Suíte"}},
     ]},
    {"id": "cv_03", "category": "complex_virtual_home", "system": DENSE_VIRTUAL_HOME, "strict_count": True,
     "user": "Ativa o modo jantar, pausa a TV da sala e dá play no som da sala",
     "expected_tools": [
         {"name": "HassTurnOn", "args_contains": {"name": "Modo jantar"}},
         {"name": "HassMediaPause", "args_any_of": {"name": ["TV da sala", "Televisão da sala"]}},
         {"name": "HassMediaUnpause", "args_any_of": {"name": ["Som da sala", "Caixa de som da sala"]}},
     ]},
    {"id": "cv_04", "category": "complex_virtual_home", "system": DENSE_VIRTUAL_HOME, "strict_count": True,
     "user": "Liga a cafeteira, abre a persiana da sala toda e desliga o ar-condicionado do escritório",
     "expected_tools": [
         {"name": "HassTurnOn", "forbid_device_class": True, "args_any_of": {"name": ["Tomada da cafeteira", "Cafeteira"], "area": "Cozinha"}},
         {"name": "HassSetPosition", "args_contains": {"position": 100}, "args_any_of": {"name": "Persiana da sala", "area": "Sala"}},
         {"name": "HassTurnOff", "args_any_of": {"name": ["Ar-condicionado do escritório", "Ar do escritório"], "area": "Escritório"}},
     ]},
    {"id": "cv_05", "category": "complex_virtual_home", "system": DENSE_VIRTUAL_HOME, "strict_count": True,
     "user": "Desliga a luz da sala mas deixa o spot da sala ligado",
     "expected_tools": [{"name": "HassTurnOff", "forbid_device_class": True, "args_contains": {"name": "Luz da sala"}}]},
    {"id": "cv_06", "category": "complex_virtual_home", "system": DENSE_VIRTUAL_HOME, "strict_count": True,
     "user": "Bota o ventilador do quarto de hóspedes em 65 por cento e apaga a luz de lá",
     "expected_tools": [
         {"name": "HassFanSetSpeed", "args_contains": {"percentage": 65},
          "args_any_of": {"name": "Ventilador do quarto de hóspedes", "area": "Quarto de hóspedes"}},
         {"name": "HassTurnOff", "forbid_device_class": True,
          "args_any_of": {"name": "Luz do quarto de hóspedes", "area": "Quarto de hóspedes"}},
     ]},
    {"id": "cv_07", "category": "complex_virtual_home", "system": DENSE_VIRTUAL_HOME, "strict_count": True,
     "user": "Coloca o volume do som da sala em 45 e não mexe na TV da sala",
     "expected_tools": [{"name": "HassSetVolume", "args_contains": {"volume_level": 45},
                         "args_any_of": {"name": ["Som da sala", "Caixa de som da sala"]}}]},
    {"id": "cv_08", "category": "complex_virtual_home", "system": DENSE_VIRTUAL_HOME, "strict_count": True,
     "user": "Liga a bomba da piscina e abre o blackout da suíte em 80 por cento",
     "expected_tools": [
         {"name": "HassTurnOn", "forbid_device_class": True, "args_any_of": {"name": "Bomba da piscina", "area": "Área externa"}},
         {"name": "HassSetPosition", "args_contains": {"position": 80},
          "args_any_of": {"name": ["Blackout da suíte", "Cortina da suíte"], "area": "Suíte"}},
     ]},
    {"id": "cv_09", "category": "complex_virtual_home", "system": DENSE_VIRTUAL_HOME, "strict_count": True,
     "user": "Coloca o ar da sala em 23 graus e o ar do escritório em 22 graus",
     "expected_tools": [
         {"name": "HassClimateSetTemperature", "args_contains": {"temperature": 23},
          "args_any_of": {"name": ["Ar-condicionado da sala", "Ar da sala"], "area": "Sala"}},
         {"name": "HassClimateSetTemperature", "args_contains": {"temperature": 22},
          "args_any_of": {"name": ["Ar-condicionado do escritório", "Ar do escritório"], "area": "Escritório"}},
     ]},
    {"id": "cv_10", "category": "complex_virtual_home", "system": DENSE_VIRTUAL_HOME, "strict_count": True,
     "user": "Muda a fita LED da sala pra rosa com 30 por cento e apaga a luz da sala",
     "expected_tools": [
         {"name": "HassLightSet", "forbidden_args": ["temperature"],
          "args_contains": {"name": "Fita LED da sala", "color": "pink", "brightness": 30}},
         {"name": "HassTurnOff", "forbid_device_class": True, "args_contains": {"name": "Luz da sala"}},
     ]},
    {"id": "cv_11", "category": "complex_virtual_home", "system": DENSE_VIRTUAL_HOME, "strict_count": True,
     "user": "Abaixa o volume da TV da sala para 20 e fecha a persiana da sala em 25 por cento",
     "expected_tools": [
         {"name": "HassSetVolume", "args_contains": {"volume_level": 20},
          "args_any_of": {"name": ["TV da sala", "Televisão da sala"]}},
         {"name": "HassSetPosition", "args_contains": {"position": 25},
          "args_any_of": {"name": "Persiana da sala", "area": "Sala"}},
     ]},
    {"id": "cv_12", "category": "complex_virtual_home", "system": DENSE_VIRTUAL_HOME, "strict_count": True,
     "user": "Verifica se a fechadura da entrada está trancada",
     "expected_tools": [{"name_any_of": ["HassGetState", "GetLiveContext"]}]},
    {"id": "cv_13", "category": "complex_virtual_home", "system": DENSE_VIRTUAL_HOME,
     "user": "Liga o micro-ondas da cozinha",
     "expected_tools": [], "max_words": 35, "answer_contains_any": ["nao", "encontr", "exist", "micro", "disponivel"]},
    {"id": "cv_14", "category": "complex_virtual_home", "system": DENSE_VIRTUAL_HOME, "strict_count": True,
     "user": "Acende a luz da suíte em 15 por cento, liga o ar da suíte em 22 graus e desliga a bomba da piscina",
     "expected_tools": [
         {"name": "HassLightSet", "args_contains": {"brightness": 15},
          "args_any_of": {"name": ["Luz da suíte", "Lâmpada da suíte"], "area": "Suíte"}},
         {"name": "HassClimateSetTemperature", "args_contains": {"temperature": 22},
          "args_any_of": {"name": ["Ar-condicionado da suíte", "Ar da suíte"], "area": "Suíte"}},
         {"name": "HassTurnOff", "forbid_device_class": True, "args_any_of": {"name": "Bomba da piscina", "area": "Área externa"}},
     ]},
    {"id": "cv_15", "category": "complex_virtual_home", "system": DENSE_VIRTUAL_HOME, "strict_count": True,
     "user": "Bota a persiana da sala em 60 por cento, acende o abajur da sala e liga a cafeteira",
     "expected_tools": [
         {"name": "HassSetPosition", "args_contains": {"position": 60}, "args_any_of": {"name": "Persiana da sala", "area": "Sala"}},
         {"name": "HassTurnOn", "forbid_device_class": True, "args_contains": {"name": "Abajur da sala"}},
         {"name": "HassTurnOn", "forbid_device_class": True, "args_any_of": {"name": ["Tomada da cafeteira", "Cafeteira"], "area": "Cozinha"}},
     ]},
]


def check_leakage(cases: list[dict]) -> list[str]:
    existing = set()
    for fname in ("eval_ha_ptbr_50.jsonl", "eval_ha_ptbr_v2_100.jsonl", "distilled_ha_ptbr.jsonl"):
        p = BASE_DIR / "data" / fname
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("user"):
                existing.add(row["user"].strip().lower())
            for m in row.get("messages") or []:
                if m.get("role") == "user" and m.get("content"):
                    existing.add(m["content"].strip().lower())
    leaks = []
    for c in cases:
        u = c.get("user") or next((m["content"] for m in reversed(c.get("messages", [])) if m["role"] == "user"), "")
        if u.strip().lower() in existing:
            leaks.append(f"{c['id']}: {u}")
    return leaks


def main():
    assert len(CASES) == 100, f"Esperado 100 casos, obtido {len(CASES)}"
    ids = [c["id"] for c in CASES]
    assert len(ids) == len(set(ids)), "IDs duplicados!"

    leaks = check_leakage(CASES)
    if leaks:
        print(f"AVISO: {len(leaks)} prompts coincidem com v1/v2/distilled:")
        for lk in leaks:
            print("  -", lk)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for c in CASES:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    cats = {}
    for c in CASES:
        cats[c["category"]] = cats.get(c["category"], 0) + 1
    print(f"Gerado {OUT_PATH} com {len(CASES)} casos HARD.")
    print("Categorias:", json.dumps(cats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
