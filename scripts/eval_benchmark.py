#!/usr/bin/env python3
"""
Benchmark de avaliação v2 para modelos locais no Home Assistant Assist (pt-BR).
100% retrocompatível com eval_ha_ptbr_50.jsonl (v1) e com suporte completo à v2:
- Multi-turn (histórico user/assistant/tool_calls/tool)
- Validação estrita de contagem de tools, argumentos permitidos/proibidos e alternativas de tool
- Checagem factual / grounding numérico pós-tool_response
- Conformidade TTS (sem markdown, siglas, emojis, vazamento de thinking/tags, limite de palavras)
- Métricas de latência p50/p95 + timings nativos do llama-server (TTFT/prompt_ms, tok/s, cache_n)
"""

import argparse
import json
import re
import statistics
import time
import unicodedata
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
TOOLS_PATH = BASE_DIR / "data" / "assist_tools.json"
DEFAULT_EVAL_PATH = BASE_DIR / "data" / "eval_ha_ptbr_50.jsonl"

TTS_BAD_PATTERNS = [
    (r"[*_`#]", "markdown"),
    (r"°\s*[CFcf]\b", "simbolo_grau"),
    (r"\b\d+\s*%", "simbolo_porcento"),
    (r"\b\d+(?:[.,]\d+)?\s*km/h\b", "sigla_kmh"),
    (r"\b\d+(?:[.,]\d+)?\s*mm\b", "sigla_mm"),
    (r"\b\d+(?:[.,]\d+)?\s*m\b", "sigla_m"),
    (r"[\U0001F300-\U0001FAFF\u2600-\u27BF]", "emoji"),
    (r"<\|?(?:think|channel|tool_call|tool_response|turn)[^>]*>?", "token_leak"),
    (r"</?(?:think|tool_call|tool_response)>", "tag_leak"),
]


def normalize_text(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def check_tts_clean(text: str, max_words: int | None = None) -> list[str]:
    issues = []
    for pat, label in TTS_BAD_PATTERNS:
        if re.search(pat, text):
            issues.append(label)
    if max_words is not None:
        wc = len(text.split())
        if wc > max_words:
            issues.append(f"too_long:{wc}>{max_words}")
    return issues


def build_messages(case: dict) -> list[dict]:
    msgs = [{"role": "system", "content": case["system"]}]
    if "messages" in case and case["messages"]:
        msgs.extend(case["messages"])
    else:
        msgs.append({"role": "user", "content": case["user"]})
    return msgs


def call_llm(
    endpoint: str,
    model: str,
    messages: list[dict],
    tools: list,
    max_tokens: int = 180,
    temperature: float = 0.2,
) -> tuple[dict, float]:
    payload = {
        "model": model,
        "messages": messages,
        "tools": tools,
        "temperature": temperature,
        "top_p": 0.9,
        "max_tokens": max_tokens,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{endpoint.rstrip('/')}/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return body, elapsed_ms


def match_arg_value(expected, actual) -> bool:
    if isinstance(expected, list):
        av_list = [normalize_text(str(x)) for x in (actual if isinstance(actual, list) else [actual])]
        return any(normalize_text(str(x)) in av_list or any(normalize_text(str(x)) in a for a in av_list) for x in expected)
    if isinstance(expected, (int, float)):
        try:
            return abs(float(actual) - float(expected)) <= 0.5
        except (TypeError, ValueError):
            return False
    return normalize_text(str(expected)) in normalize_text(str(actual))


def check_tool_spec(exp: dict, cand: dict) -> tuple[bool, str]:
    args = cand["arguments"]
    if "_parse_error" in args:
        return False, "json_parse_error"
    if exp.get("forbid_device_class") and args.get("device_class"):
        return False, "forbidden_device_class_sent"
    for bad_arg in exp.get("forbidden_args", []):
        if bad_arg in args and args[bad_arg] not in (None, "", []):
            return False, f"forbidden_arg:{bad_arg}={args[bad_arg]}"
    for k, v in exp.get("args_contains", {}).items():
        if k not in args or args[k] in (None, "", []):
            return False, f"missing_arg:{k}"
        if not match_arg_value(v, args[k]):
            return False, f"arg_mismatch:{k}={args[k]}"
    # args_any_of: at least one key in dict must match (e.g. name OR area)
    any_of = exp.get("args_any_of")
    if any_of:
        matched_any = False
        for k, v in any_of.items():
            if k in args and args[k] not in (None, "", []) and match_arg_value(v, args[k]):
                matched_any = True
                break
        if not matched_any:
            return False, f"args_any_of_mismatch:{list(any_of.keys())}"
    return True, ""


def evaluate_case(case: dict, response: dict) -> dict:
    choice = response["choices"][0]["message"]
    content = (choice.get("content") or "").strip()
    tool_calls = choice.get("tool_calls") or []
    usage = response.get("usage") or {}
    timings = response.get("timings") or {}

    parsed_calls = []
    for tc in tool_calls:
        fn = tc.get("function", {})
        name = fn.get("name", "")
        raw_args = fn.get("arguments", "{}")
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError:
                args = {"_parse_error": raw_args}
        else:
            args = raw_args or {}
        parsed_calls.append({"name": name, "arguments": args})

    expected_tools = case.get("expected_tools", [])
    actual_names = [c["name"] for c in parsed_calls]

    tool_ok = True
    reasons = []

    if not expected_tools:
        if actual_names:
            tool_ok = False
            reasons.append(f"unexpected_tool_calls:{actual_names}")
    else:
        if case.get("strict_count", False) and len(parsed_calls) != len(expected_tools):
            tool_ok = False
            reasons.append(f"tool_count_mismatch:got={len(parsed_calls)},exp={len(expected_tools)}")

        used_indices = set()
        for exp in expected_tools:
            allowed_names = exp.get("name_any_of") or [exp["name"]]
            candidates = [(i, c) for i, c in enumerate(parsed_calls) if c["name"] in allowed_names and i not in used_indices]
            if not candidates:
                tool_ok = False
                reasons.append(f"missing_tool:{'/'.join(allowed_names)}")
                continue
            best_idx = None
            last_err = ""
            for i, cand in candidates:
                ok, err = check_tool_spec(exp, cand)
                if ok:
                    best_idx = i
                    break
                last_err = err
            if best_idx is not None:
                used_indices.add(best_idx)
            else:
                tool_ok = False
                reasons.append(f"{'/'.join(allowed_names)}:{last_err}")

    # Content / factual grounding checks (for no-tool responses or post-tool TTS turns)
    content_ok = True
    content_reasons = []
    norm_content = normalize_text(content)

    if not expected_tools and not content:
        tool_ok = False
        content_ok = False
        reasons.append("empty_response")

    ans_any = case.get("answer_contains_any")
    if ans_any:
        if not any(normalize_text(opt) in norm_content for opt in ans_any):
            content_ok = False
            content_reasons.append(f"missing_any:{ans_any[:3]}")

    ans_groups = case.get("answer_contains_all_groups")
    if ans_groups:
        for grp in ans_groups:
            if not any(normalize_text(opt) in norm_content for opt in grp):
                content_ok = False
                content_reasons.append(f"missing_fact:{grp[0]}")

    ans_forbids = case.get("answer_forbids")
    if ans_forbids:
        for bad in ans_forbids:
            if normalize_text(bad) in norm_content:
                content_ok = False
                content_reasons.append(f"forbidden_text:{bad}")

    tts_issues = check_tts_clean(content, max_words=case.get("max_words")) if content else []
    tts_ok = len(tts_issues) == 0

    user_label = case.get("user") or next(
        (m.get("content", "") for m in reversed(case.get("messages", [])) if m.get("role") == "user"),
        case["id"],
    )

    return {
        "id": case["id"],
        "category": case["category"],
        "user": user_label,
        "tool_ok": tool_ok,
        "tts_ok": tts_ok,
        "content_ok": content_ok,
        "tts_issues": tts_issues,
        "reasons": reasons + content_reasons,
        "actual_calls": parsed_calls,
        "content": content,
        "completion_tokens": usage.get("completion_tokens", 0),
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "prompt_ms": round(timings["prompt_ms"], 1) if "prompt_ms" in timings else None,
        "predicted_ms": round(timings["predicted_ms"], 1) if "predicted_ms" in timings else None,
        "predicted_per_second": round(timings["predicted_per_second"], 2) if "predicted_per_second" in timings else None,
        "cache_n": timings.get("cache_n"),
    }


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (pct / 100.0)
    f = int(k)
    c = min(f + 1, len(s) - 1)
    return s[f] + (s[c] - s[f]) * (k - f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", default="http://127.0.0.1:8088/v1")
    parser.add_argument("--model", default="gemma4-e2b")
    parser.add_argument("--eval-file", default=str(DEFAULT_EVAL_PATH))
    parser.add_argument("--output", default=str(BASE_DIR / "results" / "baseline_eval.json"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.2)
    args = parser.parse_args()

    tools = json.loads(TOOLS_PATH.read_text(encoding="utf-8"))
    cases = [json.loads(line) for line in Path(args.eval_file).read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit > 0:
        cases = cases[:args.limit]

    results = []
    latencies = []
    prompt_ms_list = []
    tps_list = []

    print(f"Running {len(cases)} eval cases against {args.endpoint} ({args.model})...\n")
    for idx, case in enumerate(cases, 1):
        try:
            msgs = build_messages(case)
            resp, ms = call_llm(args.endpoint, args.model, msgs, tools, temperature=args.temperature)
            res = evaluate_case(case, resp)
            res["latency_ms"] = round(ms, 1)
            latencies.append(ms)
            if res["prompt_ms"] is not None:
                prompt_ms_list.append(res["prompt_ms"])
            if res["predicted_per_second"] is not None:
                tps_list.append(res["predicted_per_second"])
        except Exception as exc:
            res = {
                "id": case["id"],
                "category": case["category"],
                "user": case.get("user", case["id"]),
                "tool_ok": False,
                "tts_ok": False,
                "content_ok": False,
                "tts_issues": [],
                "reasons": [f"exception:{exc}"],
                "actual_calls": [],
                "content": "",
                "latency_ms": 0.0,
                "completion_tokens": 0,
                "prompt_tokens": 0,
                "prompt_ms": None,
                "predicted_ms": None,
                "predicted_per_second": None,
                "cache_n": None,
            }
        results.append(res)
        passed = res["tool_ok"] and res["tts_ok"] and res["content_ok"]
        status = "PASS" if passed else "FAIL"
        detail = res["reasons"] or res["tts_issues"] or "ok"
        print(f"[{idx:03d}/{len(cases):03d}] {status} | {res['category']:20s} | {res['latency_ms']:6.0f}ms | {res['user'][:40]:40s} | {detail}")

    total = len(results)
    tool_pass = sum(1 for r in results if r["tool_ok"])
    tts_pass = sum(1 for r in results if r["tts_ok"])
    content_pass = sum(1 for r in results if r["content_ok"])
    all_pass = sum(1 for r in results if r["tool_ok"] and r["tts_ok"] and r["content_ok"])

    by_cat = {}
    for r in results:
        c = r["category"]
        by_cat.setdefault(c, {"total": 0, "tool_ok": 0, "tts_ok": 0, "content_ok": 0, "both_ok": 0})
        by_cat[c]["total"] += 1
        by_cat[c]["tool_ok"] += int(r["tool_ok"])
        by_cat[c]["tts_ok"] += int(r["tts_ok"])
        by_cat[c]["content_ok"] += int(r["content_ok"])
        by_cat[c]["both_ok"] += int(r["tool_ok"] and r["tts_ok"] and r["content_ok"])

    summary = {
        "model": args.model,
        "eval_file": str(Path(args.eval_file).name),
        "endpoint": args.endpoint,
        "total": total,
        "tool_accuracy_pct": round(100.0 * tool_pass / total, 1),
        "tts_compliance_pct": round(100.0 * tts_pass / total, 1),
        "content_accuracy_pct": round(100.0 * content_pass / total, 1),
        "overall_pass_pct": round(100.0 * all_pass / total, 1),
        "avg_latency_ms": round(statistics.mean(latencies), 1) if latencies else 0,
        "median_latency_ms": round(statistics.median(latencies), 1) if latencies else 0,
        "p95_latency_ms": round(percentile(latencies, 95), 1) if latencies else 0,
        "avg_prompt_ms": round(statistics.mean(prompt_ms_list), 1) if prompt_ms_list else None,
        "avg_decode_tps": round(statistics.mean(tps_list), 2) if tps_list else None,
        "avg_completion_tokens": round(statistics.mean([r["completion_tokens"] for r in results]), 1),
        "by_category": by_cat,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"summary": summary, "results": results}, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
