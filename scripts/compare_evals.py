#!/usr/bin/env python3
"""
Compara 2 ou mais arquivos de resultado gerados pelo eval_benchmark.py lado a lado.
Uso:
  python3 scripts/compare_evals.py results/v2_gemma4.json results/v2_nemotron.json results/v2_lfm3.json
"""

import json
import sys
from pathlib import Path


def load_eval(path: str) -> tuple[str, dict, dict[str, dict]]:
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    label = p.stem
    by_id = {r["id"]: r for r in data["results"]}
    return label, data["summary"], by_id


def passed(r: dict) -> bool:
    return bool(r.get("tool_ok") and r.get("tts_ok") and r.get("content_ok", True))


def main():
    if len(sys.argv) < 2:
        print("Uso: python3 scripts/compare_evals.py <eval1.json> [eval2.json ...]")
        sys.exit(1)

    runs = [load_eval(p) for p in sys.argv[1:]]

    print("## Resumo Geral\n")
    header = "| Métrica | " + " | ".join(label for label, _, _ in runs) + " |"
    sep = "| :--- | " + " | ".join("---:" for _ in runs) + " |"
    print(header)
    print(sep)

    metrics = [
        ("Overall Pass (%)", "overall_pass_pct"),
        ("Tool Accuracy (%)", "tool_accuracy_pct"),
        ("TTS Compliance (%)", "tts_compliance_pct"),
        ("Content/Grounding (%)", "content_accuracy_pct"),
        ("Latência Média (ms)", "avg_latency_ms"),
        ("Latência p50 (ms)", "median_latency_ms"),
        ("Latência p95 (ms)", "p95_latency_ms"),
        ("Prompt / TTFT (ms)", "avg_prompt_ms"),
        ("Decode (tok/s)", "avg_decode_tps"),
        ("Avg Completion Tokens", "avg_completion_tokens"),
    ]
    for title, key in metrics:
        vals = [str(s.get(key, "—")) for _, s, _ in runs]
        print(f"| {title} | " + " | ".join(vals) + " |")

    cats = list(runs[0][1].get("by_category", {}).keys())
    print("\n## Por Categoria (Pass / Total)\n")
    print("| Categoria | " + " | ".join(label for label, _, _ in runs) + " |")
    print("| :--- | " + " | ".join("---:" for _ in runs) + " |")
    for cat in cats:
        vals = []
        for _, s, _ in runs:
            c = s.get("by_category", {}).get(cat, {})
            t = c.get("total", 0)
            ok = c.get("both_ok", 0)
            pct = f"{100.0 * ok / t:.0f}%" if t else "—"
            vals.append(f"{ok}/{t} ({pct})")
        print(f"| `{cat}` | " + " | ".join(vals) + " |")

    if len(runs) >= 2:
        print("\n## Divergências Caso a Caso\n")
        all_ids = list(runs[0][2].keys())
        diffs = 0
        for cid in all_ids:
            statuses = [passed(by_id[cid]) for _, _, by_id in runs if cid in by_id]
            if len(set(statuses)) > 1:
                diffs += 1
                row = []
                for label, _, by_id in runs:
                    r = by_id.get(cid)
                    if not r:
                        row.append(f"{label}=N/A")
                    elif passed(r):
                        row.append(f"{label}=PASS")
                    else:
                        why = ",".join(r.get("reasons") or r.get("tts_issues") or ["fail"])
                        row.append(f"{label}=FAIL({why})")
                user_txt = runs[0][2][cid].get("user", "")[:45]
                print(f"- `{cid}` ({user_txt}): " + " | ".join(row))
        if diffs == 0:
            print("Nenhuma divergência entre os modelos.")


if __name__ == "__main__":
    main()
