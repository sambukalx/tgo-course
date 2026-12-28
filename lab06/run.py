"""Измерить три варианта Qwen3 через llama-server или пересчитать журнал."""

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from lab05.run import ENCODER, K, MODEL, parse, read_data, refused, shares, write_json

VARIANTS = ("bf16", "q8_0", "q4_k_m")
CONTEXT = 4096


def percentile95(times: list[float]) -> float:
    """В задании нумерация с единицы, без интерполяции между наблюдениями."""
    return sorted(times)[math.ceil(.95 * len(times)) - 1]


def summarize(rows: list[dict], questions: list[dict]) -> dict:
    """Пересчитать результаты по ответам модели. Прогрев не входит в статистику."""
    if set(row["variant"] for row in rows) != set(VARIANTS):
        raise ValueError("Нужны все три варианта весов")
    measurements, versions = {}, set()
    for name in VARIANTS:
        group = [r for r in rows if r["variant"] == name]
        warm = [r for r in group if r["warmup"]]
        active = [r for r in group if not r["warmup"]]
        if len(warm) != 1 or Counter(r["id"] for r in active) != Counter(q["id"] for q in questions):
            raise ValueError(f"{name} - нужен прогрев и ровно один ответ на каждый вопрос")
        for r in group:
            if not (0 < r["ttft_sec"] <= r["total_sec"] and r["output_tokens"] > 0 and r["prompt_tokens"] > 0):
                raise ValueError(f"{name} - неверное измерение для вопроса {r['id']}")
            if (r["answer"], r["source"]) != parse(r["raw"]):
                raise ValueError(f"{name} - ответ расходится с исходным текстом для вопроса {r['id']}")
        info = warm[0]["measurement"]
        versions.add(info["server"])
        by_id = {r["id"]: r["answer"] for r in active}
        answers = [by_id[q["id"]] for q in questions]
        n = len(active)
        total = [r["total_sec"] for r in active]
        latency = [r["ttft_sec"] for r in active]
        tokens = sum(r["output_tokens"] for r in active)
        generation_sec = sum(t - lag for t, lag in zip(total, latency, strict=True))
        if generation_sec <= 0:
            raise ValueError("В журнале нет времени генерации после первого токена")
        measurements[name] = dict(
            file=info["file"], file_bytes=info["file_bytes"], rss_bytes=info["rss_bytes"],
            n_requests=n, ttft_mean=sum(latency) / n, total_mean=sum(total) / n,
            total_p95=percentile95(total), tokens_per_second=tokens / generation_sec,
            prompt_tokens_mean=sum(r["prompt_tokens"] for r in active) / n, output_tokens_total=tokens,
            refusal_rate=sum(refused(a) for a in answers) / n, **shares(questions, answers))
    if len(versions) != 1:
        raise ValueError("Версии серверов в журнале различаются")
    return dict(model=MODEL, encoder=ENCODER, server=versions.pop(), k=K, ctx_size=CONTEXT,
                n_questions=len(questions), variants=measurements)


def read_journal(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError("Нет requests.jsonl. Сначала выполните полный прогон лабораторной 6.")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
