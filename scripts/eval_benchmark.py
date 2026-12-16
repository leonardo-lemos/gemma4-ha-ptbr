#!/usr/bin/env python3
"""
Benchmark de avaliação para Gemma 4 E2B no Home Assistant (pt-BR).
Avalia precisão de tool-calling, conformidade TTS, ausência de device_class
indevido em luzes, generalização para casas inéditas e latência no S20 FE.
"""

import argparse
import json
import re
import statistics
import time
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
]


def check_tts_clean(text: str) -> list[str]:
    issues = []
    for pat, label in TTS_BAD_PATTERNS:
        if re.search(pat, text):
            issues.append(label)
    return issues


def call_llm(endpoint: str, model: str, system_prompt: str, user_msg: str, tools: list, max_tokens: int = 180) -> tuple[dict, float]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
        ],
        "tools": tools,
        "temperature": 0.2,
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


def evaluate_case(case: dict, response: dict) -> dict:
    choice = response["choices"][0]["message"]
    content = (choice.get("content") or "").strip()
    tool_calls = choice.get("tool_calls") or []
    usage = response.get("usage") or {}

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
        for exp in expected_tools:
            exp_name = exp["name"]
            matched = [c for c in parsed_calls if c["name"] == exp_name]
            if not matched:
                tool_ok = False
                reasons.append(f"missing_tool:{exp_name}")
                continue
            # Validate arguments on best matching call
            best_ok = False
            last_err = ""
            for cand in matched:
                args = cand["arguments"]
                if "_parse_error" in args:
                    last_err = "json_parse_error"
                    continue
                if exp.get("forbid_device_class") and "device_class" in args and args["device_class"]:
                    last_err = "forbidden_device_class_sent"
                    continue
                sub_ok = True
                for k, v in exp.get("args_contains", {}).items():
                    if k not in args:
                        sub_ok = False
                        last_err = f"missing_arg:{k}"
                        break
                    av = args[k]
                    if isinstance(v, list):
                        av_list = [str(x).lower() for x in (av if isinstance(av, list) else [av])]
                        if not any(str(x).lower() in av_list for x in v):
                            sub_ok = False
                            last_err = f"arg_mismatch:{k}={av}"
                            break
                    elif isinstance(v, (int, float)):
                        try:
                            if abs(float(av) - float(v)) > 0.5:
                                sub_ok = False
                                last_err = f"arg_mismatch:{k}={av}"
                                break
                        except (TypeError, ValueError):
                            sub_ok = False
                            last_err = f"arg_type:{k}={av}"
                            break
                    else:
                        if str(v).lower() not in str(av).lower():
                            sub_ok = False
                            last_err = f"arg_mismatch:{k}={av}"
                            break
                if sub_ok:
                    best_ok = True
                    break
            if not best_ok:
                tool_ok = False
                reasons.append(f"{exp_name}:{last_err}")

    tts_issues = check_tts_clean(content) if content else []
    tts_ok = len(tts_issues) == 0

    # If no tool call expected, require a non-empty pt-BR text response
    if not expected_tools and not content:
        tool_ok = False
        reasons.append("empty_response")

    return {
        "id": case["id"],
        "category": case["category"],
        "user": case["user"],
        "tool_ok": tool_ok,
        "tts_ok": tts_ok,
        "tts_issues": tts_issues,
        "reasons": reasons,
        "actual_calls": parsed_calls,
        "content": content,
        "completion_tokens": usage.get("completion_tokens", 0),
        "prompt_tokens": usage.get("prompt_tokens", 0),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", default="http://127.0.0.1:8088/v1")
    parser.add_argument("--model", default="gemma4-e2b")
    parser.add_argument("--eval-file", default=str(DEFAULT_EVAL_PATH))
    parser.add_argument("--output", default=str(BASE_DIR / "results" / "baseline_eval.json"))
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    tools = json.loads(TOOLS_PATH.read_text(encoding="utf-8"))
    cases = [json.loads(line) for line in Path(args.eval_file).read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit > 0:
        cases = cases[:args.limit]

    results = []
    latencies = []

    print(f"Running {len(cases)} eval cases against {args.endpoint} ({args.model})...\n")
    for idx, case in enumerate(cases, 1):
        try:
            resp, ms = call_llm(args.endpoint, args.model, case["system"], case["user"], tools)
            res = evaluate_case(case, resp)
            res["latency_ms"] = round(ms, 1)
            latencies.append(ms)
        except Exception as exc:
            res = {
                "id": case["id"],
                "category": case["category"],
                "user": case["user"],
                "tool_ok": False,
                "tts_ok": False,
                "tts_issues": [],
                "reasons": [f"exception:{exc}"],
                "actual_calls": [],
                "content": "",
                "latency_ms": 0.0,
                "completion_tokens": 0,
                "prompt_tokens": 0,
            }
        results.append(res)
        status = "PASS" if (res["tool_ok"] and res["tts_ok"]) else "FAIL"
        print(f"[{idx:02d}/{len(cases):02d}] {status} | {res['category']:16s} | {res['latency_ms']:6.0f}ms | {res['user'][:42]:42s} | {res['reasons'] or res['tts_issues'] or 'ok'}")

    total = len(results)
    tool_pass = sum(1 for r in results if r["tool_ok"])
    tts_pass = sum(1 for r in results if r["tts_ok"])
    both_pass = sum(1 for r in results if r["tool_ok"] and r["tts_ok"])

    by_cat = {}
    for r in results:
        c = r["category"]
        by_cat.setdefault(c, {"total": 0, "tool_ok": 0, "tts_ok": 0, "both_ok": 0})
        by_cat[c]["total"] += 1
        by_cat[c]["tool_ok"] += int(r["tool_ok"])
        by_cat[c]["tts_ok"] += int(r["tts_ok"])
        by_cat[c]["both_ok"] += int(r["tool_ok"] and r["tts_ok"])

    summary = {
        "model": args.model,
        "endpoint": args.endpoint,
        "total": total,
        "tool_accuracy_pct": round(100.0 * tool_pass / total, 1),
        "tts_compliance_pct": round(100.0 * tts_pass / total, 1),
        "overall_pass_pct": round(100.0 * both_pass / total, 1),
        "avg_latency_ms": round(statistics.mean(latencies), 1) if latencies else 0,
        "median_latency_ms": round(statistics.median(latencies), 1) if latencies else 0,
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
