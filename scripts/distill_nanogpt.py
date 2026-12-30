#!/usr/bin/env python3
"""
Pipeline de destilação multi-professor via assinatura NanoGPT (OpenAI-compatible)
para treinar Gemma 4 E2B e LFM3-1.7B no Home Assistant Assist em PT-BR.

Características:
- Gera 5 exemplos por chamada (economiza ~75% da cota semanal de input tokens)
- Trio de professores (todos com :thinking ligado na geração, mas <think> descartado ao salvar):
    * 40% qwen/qwen3.5-397b-a17b:thinking
    * 40% deepseek/deepseek-v4-pro-0813:thinking
    * 20% google/gemma-4-31b-it:thinking
- Camada 1: Validador determinístico (schema assist_tools.json, is_tts_clean, zero eval leakage)
- Camada 2: Cross-Judge (deepseek/deepseek-v4.1-flash-1214:thinking) em lotes de 5
- Checkpoint incremental + --resume + backoff exponencial em HTTP 429/5xx
- Saída neutra em data/distilled_ha_ptbr.jsonl (consumida por build_dataset_ptbr.py e build_dataset_lfm3.py)

Uso:
  doppler run -p killkiss -c prd -- python3 scripts/distill_nanogpt.py --pilot 25
  doppler run -p killkiss -c prd -- python3 scripts/distill_nanogpt.py --target 3000 --resume
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

# Permite importar build_dataset_ptbr estando em qualquer cwd
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import build_dataset_ptbr as b  # noqa: E402

BASE_DIR = SCRIPT_DIR.parent
EVAL_V2_PATH = BASE_DIR / "data" / "eval_ha_ptbr_v2_100.jsonl"
EVAL_V3_PATH = BASE_DIR / "data" / "eval_ha_ptbr_v3_hard_100.jsonl"
DEFAULT_RAW_PATH = BASE_DIR / "data" / "distilled_raw.jsonl"
DEFAULT_OUT_PATH = BASE_DIR / "data" / "distilled_ha_ptbr.jsonl"
DEFAULT_REJECTED_PATH = BASE_DIR / "data" / "distilled_rejected.jsonl"

DEFAULT_BASE_URL = os.environ.get(
    "NANOGPT_BASE_URL",
    "https://nano-gpt.com/api/subscription/v1",
).rstrip("/")

TEACHERS: list[tuple[str, int]] = [
    ("qwen/qwen3.5-397b-a17b:thinking", 40),
    ("deepseek/deepseek-v4-pro-0813:thinking", 40),
    ("google/gemma-4-31b-it:thinking", 20),
]

DEFAULT_JUDGE_MODEL = "deepseek/deepseek-v4.1-flash-1214:thinking"

CATEGORIES: list[tuple[str, int, str]] = [
    (
        "distilled_multi_action_stt",
        25,
        "Comandos compostos (2 a 3 ações na mesma frase), pedidos indiretos naturais em PT-BR "
        "(ex.: 'tá muito escuro aqui no quarto', 'cheguei em casa, ilumina o quintal e liga a TV') "
        "e frases com ruído realista de transcrição de voz (STT) sem pontuação ou com pequenos erros fonéticos "
        "(ex.: 'lus', 'arandela', 'teve', 'interfon', 'cosinha', 'escritorio'). "
        "Execute todas as tool_calls corretas em paralelo ou sequência e termine com confirmação curta e natural para TTS.",
    ),
    (
        "distilled_when2call_negatives",
        20,
        "Casos negativos e anti-alucinação onde NÃO se deve chamar nenhuma tool de controle: "
        "(a) usuário pede dispositivo ou cômodo que NÃO existe no Static Context; "
        "(b) desistências/negações ('esquece, não apaga a luz não', 'deixa assim mesmo'); "
        "(c) perguntas sobre fatos, nomes, filmes ou lugares fictícios/inventados onde o assistente deve admitir claramente que não sabe, sem inventar nada; "
        "(d) cumprimentos ou agradecimentos curtos.",
    ),
    (
        "distilled_tool_grounding_tts",
        20,
        "Consultas que exigem chamar 1 tool de informação (intent_script__ConsultarClima, "
        "intent_script__ConsultarClimaAmanha, intent_script__ConsultarMar, intent_script__ConsultarMarAmanha, "
        "HassGetState, GetLiveContext ou GetDateTime), incluir uma mensagem role='tool' com retorno JSON realista "
        "e finalizar com resposta falada em 1 a 2 frases fiel aos números do retorno, escrevendo unidades por extenso "
        "(graus, por cento, metros, milímetros, quilômetros por hora).",
    ),
    (
        "distilled_multi_turn_followup",
        15,
        "Diálogos de 2 ou 3 turnos (user -> assistant [com/sem tool] -> user -> assistant) usando referências "
        "anáforicas e continuidade natural em PT-BR (ex.: turno 1 liga a luz do quarto; turno 2 'deixa ela em trinta por cento' "
        "ou 'pensando bem, pode apagar'; ou turno 1 pergunta o tempo hoje e turno 2 'e amanhã?'). "
        "Cada turno de tool_call deve ter sua respectiva resposta role='tool' seguida da resposta falada.",
    ),
    (
        "distilled_cloud_delegation",
        10,
        "Roteamento entre nuvem e local: metade dos exemplos com pedido explícito para pesquisar na nuvem / consultar o Gemini "
        "(chamando script__consultar_ia_nuvem + retorno role='tool' + resposta falada limpa em 2 frases); "
        "outra metade com pedidos sobre a casa, clima, mar ou horas onde NÃO se deve chamar script__consultar_ia_nuvem "
        "(usar a tool local certa).",
    ),
    (
        "distilled_general_qa_ptbr",
        10,
        "Perguntas curtas e factuais de conhecimento geral ou cotidiano em PT-BR (sem chamar nenhuma tool), "
        "respondidas com precisão em 1 a 2 frases naturais para leitura em voz alta (TTS), sem markdown, listas, emojis ou siglas.",
    ),
]

HARD_CATEGORIES: list[tuple[str, int, str]] = [
    (
        "distilled_hard_self_correction",
        25,
        "Autocorreção e conflito no meio da mesma frase falada pelo usuário em PT-BR: "
        "(a) usuário começa pedindo uma ação e se corrige ('acende a luz do quarto, não, espera, apaga ela' -> chamar SOMENTE HassTurnOff); "
        "(b) muda o valor/cor/dispositivo no meio ('coloca em azul, quer dizer, deixa laranja com 40 por cento' -> SOMENTE HassLightSet com color='orange', brightness=40, SEM temperature); "
        "(c) pede duas ações e desiste de uma ('liga a TV e apaga as arandelas... ah deixa as arandelas quietas, só liga a TV' -> SOMENTE 1 tool_call da TV); "
        "(d) cancela tudo no fim ('muda pra verde... não, cancela, deixa como está' -> ZERO tool_calls e confirmação educada). "
        "NUNCA execute a ação cancelada/antiga — execute ESTRITAMENTE a intenção final corrigida.",
    ),
    (
        "distilled_hard_slang_stt",
        20,
        "Comandos com gírias brasileiras, coloquialismos e erros pesados de transcrição de voz (STT): "
        "ex. 'no talo'/'no máximo' -> brightness=100 ou percentage=100; 'fraquinha'/'bem baixinha' -> brightness=10 ou 15; "
        "'metade do brilho' -> brightness=50; 'mata a teve'/'desliga a tele' -> HassTurnOff TV; "
        "'silencia os aviso do porteiro' -> HassTurnOff Interfone Alertas; erros como 'qto', 'lus', 'quintau', 'brilio', 'persiana toda' (position=100). "
        "Cores em HassLightSet SEMPRE em inglês (red, blue, green, purple, pink, orange, yellow, white) e NUNCA enviar temperature junto com color.",
    ),
    (
        "distilled_hard_traps_partial",
        20,
        "Armadilhas de segurança, perguntas hipotéticas e pedidos parciais híbridos: "
        "(a) perguntas condicionais/hipotéticas ('se eu desligar a luz do quarto, o interfone continua funcionando?', 'o que acontece se eu apagar X?') -> ZERO tool_calls, apenas responder em voz natural; "
        "(b) relatos no passado ('meu irmão esqueceu a luz acesa ontem') -> ZERO tool_calls; "
        "(c) dispositivo parecido que NÃO existe no Static Context (ex.: pedir luz da sala quando só existe quarto e quintal, ou pedir volume em switch) -> ZERO tool_calls e avisar educadamente; "
        "(d) frase híbrida com 1 dispositivo REAL + 1 INEXISTENTE ('apaga a luz do quarto e fecha a cortina' quando não há cortina) -> chamar SOMENTE a tool do dispositivo real, sem inventar o inexistente, e informar no texto final.",
    ),
    (
        "distilled_hard_dense_grounding",
        20,
        "Grounding fiel em JSONs densos de clima, mar ou casa (incluindo comparações entre hoje e amanhã chamando 2 tools ou 1 tool detalhada): "
        "ex. 'qual dia vai chover mais, hoje ou amanhã?', 'o mar tá melhor hoje ou amanhã?', 'quanto de chuva vai cair e tem alerta?', 'preciso levar guarda-chuva?'. "
        "Inclua role='tool' com JSON realista contendo temperatura, chance_chuva, volume_chuva em mm, vento, ondas e alertas INMET. "
        "Na resposta falada final (TTS limpo, zero siglas/símbolos), CITE EXPLICITAMENTE os números pedidos (especialmente volume de chuva em milímetros, chance por cento, altura de ondas e alertas) sem omitir nem inventar dados.",
    ),
    (
        "distilled_hard_multiturn_math",
        15,
        "Diálogos multi-turn profundos (3 a 4 turnos) com troca de foco entre dispositivos, pronomes ambíguos ('a primeira que eu pedi', 'desfaz as duas coisas') "
        "e aritmética relativa exata (ex.: ar estava em 22 graus -> 'sobe 2 graus no da suíte' -> HassClimateSetTemperature temperature=24; "
        "luz estava em 40 por cento -> 'aumenta mais 20 por cento nela' -> brightness=60; "
        "blackout em 40 por cento -> 'abre mais 30 por cento' -> position=70; 'diminui 30 por cento' de 70 -> brightness=40). "
        "Cada turno com tool_call deve ter seu role='tool' seguido de resposta curta.",
    ),
]


def normalize_text(text: str) -> str:
    s = text.lower().strip()
    s = re.sub(r"[^\w\sà-úà-ü]", "", s)
    s = re.sub(r"\s+", " ", s)
    return s


def load_eval_prompts() -> set[str]:
    prompts: set[str] = set()
    for path in (b.EVAL_PATH, EVAL_V2_PATH, EVAL_V3_PATH):
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("user"):
                prompts.add(normalize_text(row["user"]))
            for m in row.get("messages") or []:
                if m.get("role") == "user" and m.get("content"):
                    prompts.add(normalize_text(m["content"]))
    return prompts


def build_tool_schema_index(tools: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    idx: dict[str, dict[str, Any]] = {}
    for t in tools:
        fn = t["function"]
        params = fn.get("parameters") or {}
        idx[fn["name"]] = {
            "properties": set((params.get("properties") or {}).keys()),
            "required": set(params.get("required") or []),
        }
    return idx


def compact_tools_description(tools: list[dict[str, Any]]) -> str:
    compact = []
    for t in tools:
        fn = t["function"]
        props = list((fn.get("parameters") or {}).get("properties", {}).keys())
        req = (fn.get("parameters") or {}).get("required", [])
        compact.append(
            {
                "name": fn["name"],
                "description": fn.get("description", ""),
                "params": props,
                "required": req,
            }
        )
    return json.dumps(compact, ensure_ascii=False)


def strip_thinking(text: str) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"<\|channel>thought.*?<channel\|>", "", cleaned, flags=re.DOTALL)
    return cleaned.strip()


def extract_json_payload(raw_text: str) -> Any:
    text = strip_thinking(raw_text)
    # Remove blocos markdown ```json ... ```
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()

    # Tenta parse direto
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Procura primeiro '[' ou '{' balanceado
    for opener, closer in (("[", "]"), ("{", "}")):
        start = text.find(opener)
        end = text.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError(f"JSON inválido na resposta do modelo (len={len(text)})")


class TokenTracker:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.calls = 0
        self.by_model: dict[str, dict[str, int]] = {}

    def add(self, model: str, usage: dict[str, Any] | None) -> None:
        if not usage:
            return
        pt = int(usage.get("prompt_tokens") or 0)
        ct = int(usage.get("completion_tokens") or 0)
        with self._lock:
            self.prompt_tokens += pt
            self.completion_tokens += ct
            self.calls += 1
            slot = self.by_model.setdefault(model, {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0})
            slot["calls"] += 1
            slot["prompt_tokens"] += pt
            slot["completion_tokens"] += ct

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "calls": self.calls,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "by_model": self.by_model,
            }


def call_nanogpt(
    api_key: str,
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    tracker: TokenTracker,
    temperature: float = 0.85,
    max_tokens: int = 16384,
    timeout: int = 240,
    max_retries: int = 6,
) -> str:
    url = f"{base_url}/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
        "User-Agent": "gemma4-ha-ptbr-distill/1.0",
    }

    delay = 3.0
    for attempt in range(1, max_retries + 1):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            tracker.add(model, data.get("usage"))
            choices = data.get("choices") or []
            if not choices:
                raise RuntimeError(f"Resposta sem choices: {data}")
            msg = choices[0].get("message") or {}
            content = msg.get("content") or ""
            return strip_thinking(content)
        except urllib.error.HTTPError as e:
            err_body = ""
            try:
                err_body = e.read().decode("utf-8", errors="ignore")[:300]
            except Exception:
                pass
            retryable = e.code in (408, 429, 500, 502, 503, 504)
            if not retryable or attempt == max_retries:
                raise RuntimeError(f"HTTP {e.code} em {model}: {err_body}") from e
            wait = delay * (2 ** (attempt - 1)) + random.uniform(0.5, 2.0)
            print(f"[retry {attempt}/{max_retries}] {model} HTTP {e.code}, aguardando {wait:.1f}s...", flush=True)
            time.sleep(wait)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            if attempt == max_retries:
                raise RuntimeError(f"Erro de rede/parse em {model}: {e}") from e
            wait = delay * (2 ** (attempt - 1)) + random.uniform(0.5, 2.0)
            print(f"[retry {attempt}/{max_retries}] {model} erro {e}, aguardando {wait:.1f}s...", flush=True)
            time.sleep(wait)

    raise RuntimeError(f"Falha após {max_retries} tentativas em {model}")


def validate_and_normalize_example(
    raw_ex: dict[str, Any],
    sys_prompt: str,
    category: str,
    teacher: str,
    tool_index: dict[str, dict[str, Any]],
    eval_prompts: set[str],
) -> tuple[bool, str, dict[str, Any] | None]:
    if not isinstance(raw_ex, dict):
        return False, "not_dict", None

    msgs_in = raw_ex.get("messages")
    if not isinstance(msgs_in, list) or len(msgs_in) < 2:
        return False, "invalid_messages_list", None

    # Remove qualquer system vindo do professor e injeta o sys_prompt canônico
    cleaned_msgs: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
    pending_tool_ids: list[tuple[str, str]] = []
    call_counter = 1000
    has_user = False

    for m in msgs_in:
        if not isinstance(m, dict):
            return False, "msg_not_dict", None
        role = m.get("role")
        if role == "system":
            continue
        if role not in ("user", "assistant", "tool"):
            return False, f"invalid_role:{role}", None

        if role == "user":
            if pending_tool_ids:
                return False, "unanswered_tool_call", None
            content = str(m.get("content") or "").strip()
            if not content or len(content) < 2:
                return False, "empty_user", None
            if normalize_text(content) in eval_prompts:
                return False, "eval_leakage", None
            has_user = True
            cleaned_msgs.append({"role": "user", "content": content})

        elif role == "assistant":
            if pending_tool_ids:
                return False, "assistant_before_tool_result", None
            content = strip_thinking(str(m.get("content") or "")).strip()
            tcs_raw = m.get("tool_calls") or []
            if tcs_raw and not isinstance(tcs_raw, list):
                return False, "tool_calls_not_list", None

            norm_tcs = []
            for tc in tcs_raw:
                if not isinstance(tc, dict):
                    return False, "tc_not_dict", None
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                fn_name = fn.get("name")
                if fn_name not in tool_index:
                    return False, f"unknown_tool:{fn_name}", None
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args) if args.strip() else {}
                    except json.JSONDecodeError:
                        return False, f"bad_tool_args_json:{fn_name}", None
                if args is None:
                    args = {}
                if not isinstance(args, dict):
                    return False, f"tool_args_not_dict:{fn_name}", None

                schema = tool_index[fn_name]
                unknown_keys = set(args.keys()) - schema["properties"]
                if unknown_keys:
                    return False, f"unknown_tool_args:{fn_name}:{sorted(unknown_keys)}", None
                missing_req = schema["required"] - set(args.keys())
                if missing_req:
                    return False, f"missing_required_args:{fn_name}:{sorted(missing_req)}", None

                # Regra crítica HA: nunca device_class em light ou switch
                if fn_name in ("HassTurnOn", "HassTurnOff"):
                    doms = args.get("domain") or []
                    if isinstance(doms, str):
                        doms = [doms]
                        args["domain"] = doms
                    if ("light" in doms or "switch" in doms) and "device_class" in args:
                        return False, "device_class_on_light_or_switch", None

                call_counter += 1
                tc_id = str(tc.get("id") or f"call_{call_counter}")
                norm_tcs.append(
                    {
                        "id": tc_id,
                        "type": "function",
                        "function": {"name": fn_name, "arguments": args},
                    }
                )
                pending_tool_ids.append((tc_id, fn_name))

            if content:
                if not b.is_tts_clean(content):
                    return False, "tts_dirty", None
                if len(content) > 420:
                    return False, "reply_too_long", None

            if not content and not norm_tcs:
                return False, "empty_assistant", None

            msg_obj: dict[str, Any] = {"role": "assistant"}
            if norm_tcs:
                msg_obj["tool_calls"] = norm_tcs
            if content:
                msg_obj["content"] = content
            cleaned_msgs.append(msg_obj)

        elif role == "tool":
            if not pending_tool_ids:
                return False, "unexpected_tool_msg", None
            expected_id, expected_name = pending_tool_ids.pop(0)
            tc_name = str(m.get("name") or expected_name)
            if tc_name != expected_name:
                tc_name = expected_name
            raw_content = m.get("content")
            if isinstance(raw_content, (dict, list)):
                tool_content = json.dumps(raw_content, ensure_ascii=False)
            else:
                tool_content = str(raw_content or "{}").strip()
            cleaned_msgs.append(
                {
                    "role": "tool",
                    "tool_call_id": expected_id,
                    "name": tc_name,
                    "content": tool_content,
                }
            )

    if not has_user:
        return False, "no_user_turn", None
    if pending_tool_ids:
        return False, "dangling_tool_call", None
    last = cleaned_msgs[-1]
    if last["role"] != "assistant" or not last.get("content") or last.get("tool_calls"):
        return False, "invalid_final_turn", None

    # Deduplicação determinística por conteúdo das falas (sem system)
    sig_src = json.dumps(cleaned_msgs[1:], ensure_ascii=False, sort_keys=True)
    example_id = hashlib.sha256(sig_src.encode("utf-8")).hexdigest()[:16]

    return (
        True,
        "ok",
        {
            "id": example_id,
            "category": category,
            "teacher": teacher,
            "messages": cleaned_msgs,
        },
    )


def build_generation_prompt(
    sys_prompt: str,
    tools_compact: str,
    category: str,
    cat_instruction: str,
    batch_size: int,
) -> list[dict[str, str]]:
    system_inst = (
        "Você é um especialista em gerar dados sintéticos de altíssima qualidade para fine-tuning de um "
        "assistente de voz residencial (Home Assistant Assist) em português brasileiro (PT-BR).\n"
        "REGRAS OBRIGATÓRIAS:\n"
        "1. Retorne APENAS um array JSON válido contendo exatamente o número pedido de objetos no formato "
        '{"messages": [...]}.\n'
        "2. NÃO inclua a mensagem 'system' dentro de 'messages' (ela será injetada automaticamente).\n"
        "3. Todas as respostas faladas do assistant ('content') devem ser curtas (1 a 2 frases), naturais em PT-BR falado "
        "e 100% limpas para TTS: PROIBIDO markdown (*, _, `, #), emojis, ou siglas/símbolos como °C, %, km/h, mm, m "
        "(escreva 'graus', 'por cento', 'quilômetros por hora', 'milímetros', 'metros').\n"
        "4. Use SOMENTE ferramentas existentes na lista fornecida, com parâmetros exatos do schema. "
        "NUNCA envie 'device_class' quando 'domain' incluir 'light' ou 'switch'.\n"
        "5. Sempre que o assistant fizer 'tool_calls', o próximo turno DEVE ser role='tool' com o retorno realista em JSON "
        "e o turno seguinte DEVE ser role='assistant' com a resposta falada final.\n"
        "6. Varie bastante as formulações em PT-BR (informal, direto, natural). Não repita frases."
    )
    user_inst = (
        f"Contexto da casa (system prompt que o aluno receberá):\n"
        f"---\n{sys_prompt}\n---\n\n"
        f"Ferramentas disponíveis (schema compacto):\n{tools_compact}\n\n"
        f"Categoria alvo: {category}\n"
        f"Instruções da categoria: {cat_instruction}\n\n"
        f"Gere exatamente {batch_size} exemplos distintos e realistas em formato de array JSON: "
        '[{"messages": [{"role": "user", "content": "..."}, ...]}, ...]. '
        "Responda SOMENTE com o array JSON."
    )
    return [
        {"role": "system", "content": system_inst},
        {"role": "user", "content": user_inst},
    ]


def build_judge_prompt(batch: list[dict[str, Any]], tools_compact: str) -> list[dict[str, str]]:
    items_for_judge = []
    for i, ex in enumerate(batch):
        items_for_judge.append(
            {
                "idx": i,
                "category": ex["category"],
                "static_context": ex["messages"][0]["content"],
                "conversation": ex["messages"][1:],
            }
        )

    system_inst = (
        "Você é um auditor rigoroso de datasets de fine-tuning para Home Assistant Assist em PT-BR.\n"
        "Avalie cada conversa quanto a:\n"
        "1. Tool calling 100% correto para os dispositivos do static_context (ou nenhuma tool quando não deve chamar);\n"
        "2. Zero alucinação de dispositivos, números ou fatos;\n"
        "3. Resposta falada natural em PT-BR, curta (1-2 frases) e sem markdown/siglas/emojis;\n"
        "4. Coerência com a categoria alvo.\n"
        "Retorne APENAS um array JSON com exatamente um objeto por item:\n"
        '[{"idx": 0, "approved": true, "score": 5, "reason": "motivo curto"}]'
    )
    user_inst = (
        f"Ferramentas válidas:\n{tools_compact}\n\n"
        f"Exemplos para auditar:\n{json.dumps(items_for_judge, ensure_ascii=False)}\n\n"
        "Responda SOMENTE com o array JSON de avaliações."
    )
    return [
        {"role": "system", "content": system_inst},
        {"role": "user", "content": user_inst},
    ]


def pick_weighted(rng: random.Random, items: list[tuple[Any, ...]], weight_idx: int = 1) -> tuple[Any, ...]:
    weights = [it[weight_idx] for it in items]
    return rng.choices(items, weights=weights, k=1)[0]


def load_existing_ids(paths: list[Path]) -> set[str]:
    ids: set[str] = set()
    for p in paths:
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if row.get("id"):
                    ids.add(row["id"])
            except json.JSONDecodeError:
                continue
    return ids


def append_jsonl(path: Path, rows: list[dict[str, Any]], lock: threading.Lock) -> None:
    if not rows:
        return
    with lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Destilação multi-professor via assinatura NanoGPT")
    parser.add_argument("--pilot", type=int, default=0, help="Modo piloto: gera N exemplos aprovados (ex.: 25)")
    parser.add_argument("--target", type=int, default=3000, help="Meta de exemplos aprovados no dataset final")
    parser.add_argument("--batch-size", type=int, default=5, help="Exemplos gerados por chamada de API (default: 5)")
    parser.add_argument("--workers", type=int, default=4, help="Workers paralelos (default: 4, limite NanoGPT: 16)")
    parser.add_argument("--seed", type=int, default=2026, help="Seed determinística")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="Endpoint OpenAI-compatible do NanoGPT")
    parser.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL, help="Modelo cross-judge")
    parser.add_argument("--min-score", type=int, default=4, help="Nota mínima (1-5) do juiz para aprovar")
    parser.add_argument("--skip-judge", action="store_true", help="Pula Camada 2 (cross-judge)")
    parser.add_argument("--resume", action="store_true", help="Retoma preservando exemplos já salvos")
    parser.add_argument("--mode", choices=["standard", "hard"], default="standard", help="Conjunto de categorias (standard ou hard)")
    parser.add_argument("--raw-out", type=Path, default=DEFAULT_RAW_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    parser.add_argument("--rejected-out", type=Path, default=DEFAULT_REJECTED_PATH)
    args = parser.parse_args()

    active_categories = HARD_CATEGORIES if args.mode == "hard" else CATEGORIES

    api_key = os.environ.get("NANOGPT_API_KEY", "").strip()
    if not api_key:
        print("ERRO: variável NANOGPT_API_KEY não encontrada no ambiente.", file=sys.stderr)
        print("Execute com Doppler: doppler run -p killkiss -c prd -- python3 scripts/distill_nanogpt.py --pilot 25", file=sys.stderr)
        sys.exit(1)

    target_approved = args.pilot if args.pilot > 0 else args.target
    if not args.resume and args.pilot == 0:
        for p in (args.raw_out, args.out, args.rejected_out):
            if p.exists():
                p.unlink()

    banks = json.loads(b.BANKS_PATH.read_text(encoding="utf-8"))
    tools = json.loads(b.TOOLS_PATH.read_text(encoding="utf-8"))
    tool_index = build_tool_schema_index(tools)
    tools_compact = compact_tools_description(tools)
    eval_prompts = load_eval_prompts()

    seen_ids = load_existing_ids([args.out, args.rejected_out]) if args.resume else set()
    existing_approved = len(load_existing_ids([args.out])) if args.resume else 0
    if existing_approved >= target_approved:
        print(f"Meta já atingida ({existing_approved}/{target_approved}) em {args.out}.")
        return

    rng = random.Random(args.seed + existing_approved)
    tracker = TokenTracker()
    io_lock = threading.Lock()
    state_lock = threading.Lock()

    stats = {
        "approved": existing_approved,
        "layer1_valid": 0,
        "layer1_rejected": {},
        "judge_rejected": 0,
        "api_errors": 0,
        "batches_done": 0,
    }

    # Planeja lotes com folga (~1.8x) para compensar rejeições
    needed = max(1, target_approved - existing_approved)
    max_batches = max(5, int((needed * 1.8) / args.batch_size) + 10)

    jobs = []
    for batch_idx in range(max_batches):
        cat_name, _, cat_desc = pick_weighted(rng, active_categories, weight_idx=1)
        teacher_model, _ = pick_weighted(rng, TEACHERS, weight_idx=1)
        include_real = rng.random() < 0.35
        devices = b.build_virtual_home(rng, banks, include_real_home=include_real)
        sys_prompt = b.make_system_prompt(rng, banks, devices)
        jobs.append((batch_idx, cat_name, cat_desc, teacher_model, sys_prompt))

    print(
        f"Iniciando destilação NanoGPT | meta={target_approved} (atuais={existing_approved}) "
        f"| workers={args.workers} | batch_size={args.batch_size} | judge={'OFF' if args.skip_judge else args.judge_model}",
        flush=True,
    )

    stop_event = threading.Event()

    def process_batch(job: tuple[int, str, str, str, str]) -> None:
        if stop_event.is_set():
            return
        batch_idx, cat_name, cat_desc, teacher_model, sys_prompt = job
        prompt = build_generation_prompt(sys_prompt, tools_compact, cat_name, cat_desc, args.batch_size)

        try:
            raw_reply = call_nanogpt(
                api_key=api_key,
                base_url=args.base_url,
                model=teacher_model,
                messages=prompt,
                tracker=tracker,
                temperature=0.85,
            )
            parsed = extract_json_payload(raw_reply)
            if isinstance(parsed, dict) and "examples" in parsed:
                parsed = parsed["examples"]
            if not isinstance(parsed, list):
                raise ValueError("Professor não retornou lista JSON")
        except Exception as e:
            with state_lock:
                stats["api_errors"] += 1
            print(f"[batch {batch_idx}] erro na geração ({teacher_model}): {e}", flush=True)
            return

        # Camada 1: Validador determinístico
        l1_valid: list[dict[str, Any]] = []
        l1_rej: list[dict[str, Any]] = []
        for item in parsed:
            ok, reason, norm = validate_and_normalize_example(
                item, sys_prompt, cat_name, teacher_model, tool_index, eval_prompts
            )
            if not ok or norm is None:
                with state_lock:
                    stats["layer1_rejected"][reason] = stats["layer1_rejected"].get(reason, 0) + 1
                l1_rej.append({"stage": "layer1", "reason": reason, "teacher": teacher_model, "category": cat_name, "raw": item})
                continue
            with state_lock:
                if norm["id"] in seen_ids:
                    continue
                seen_ids.add(norm["id"])
                stats["layer1_valid"] += 1
            l1_valid.append(norm)

        append_jsonl(args.raw_out, l1_valid, io_lock)
        append_jsonl(args.rejected_out, l1_rej, io_lock)

        if not l1_valid:
            return

        # Camada 2: Cross-Judge
        approved_batch: list[dict[str, Any]] = []
        judge_rej: list[dict[str, Any]] = []

        if args.skip_judge:
            approved_batch = l1_valid
        else:
            judge_prompt = build_judge_prompt(l1_valid, tools_compact)
            try:
                judge_reply = call_nanogpt(
                    api_key=api_key,
                    base_url=args.base_url,
                    model=args.judge_model,
                    messages=judge_prompt,
                    tracker=tracker,
                    temperature=0.1,
                    max_tokens=4096,
                )
                verdicts = extract_json_payload(judge_reply)
                if not isinstance(verdicts, list):
                    raise ValueError("Juiz não retornou lista JSON")
                by_idx = {int(v.get("idx", -1)): v for v in verdicts if isinstance(v, dict)}
                for idx, ex in enumerate(l1_valid):
                    v = by_idx.get(idx)
                    score = int((v or {}).get("score") or 0)
                    is_ok = bool((v or {}).get("approved")) and score >= args.min_score
                    if is_ok:
                        ex["judge_model"] = args.judge_model
                        ex["judge_score"] = score
                        approved_batch.append(ex)
                    else:
                        with state_lock:
                            stats["judge_rejected"] += 1
                        judge_rej.append(
                            {
                                "stage": "judge",
                                "reason": (v or {}).get("reason", "missing_verdict"),
                                "score": score,
                                "example": ex,
                            }
                        )
            except Exception as e:
                with state_lock:
                    stats["api_errors"] += 1
                print(f"[batch {batch_idx}] erro no juiz ({args.judge_model}): {e}", flush=True)
                return

        # Trunca se passar da meta exata
        with state_lock:
            remaining = max(0, target_approved - stats["approved"])
            to_save = approved_batch[:remaining]
            stats["approved"] += len(to_save)
            stats["batches_done"] += 1
            cur_approved = stats["approved"]
            cur_batches = stats["batches_done"]
            if cur_approved >= target_approved:
                stop_event.set()

        append_jsonl(args.out, to_save, io_lock)
        append_jsonl(args.rejected_out, judge_rej, io_lock)

        if cur_batches % 2 == 0 or cur_approved >= target_approved:
            tok = tracker.summary()
            print(
                f"[progresso] aprovados={cur_approved}/{target_approved} | lotes={cur_batches} "
                f"| L1_ok={stats['layer1_valid']} | judge_rej={stats['judge_rejected']} "
                f"| tokens_in={tok['prompt_tokens']:,} | tokens_out={tok['completion_tokens']:,}",
                flush=True,
            )

    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(process_batch, job) for job in jobs]
        for fut in concurrent.futures.as_completed(futures):
            fut.result()
            if stop_event.is_set():
                break

    elapsed = time.time() - t0
    tok = tracker.summary()
    print("\n=== RESUMO DA DESTILAÇÃO ===")
    print(f"Tempo total:      {elapsed:.1f}s")
    print(f"Aprovados finais: {stats['approved']}/{target_approved} -> {args.out}")
    print(f"Camada 1 válidos: {stats['layer1_valid']} | rejeitados: {stats['layer1_rejected']}")
    print(f"Juiz rejeitados:  {stats['judge_rejected']} | erros API: {stats['api_errors']}")
    print(f"Tokens totais:    input={tok['prompt_tokens']:,} | output={tok['completion_tokens']:,}")
    print(f"Por modelo:       {json.dumps(tok['by_model'], ensure_ascii=False)}")


if __name__ == "__main__":
    main()
