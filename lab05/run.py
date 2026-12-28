"""Ответы по снимку курса. В шестой работе используются те же поиск и промпт."""

import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

MODEL = "Qwen/Qwen3-0.6B"
MODEL_REV = "c1899de289a04d12100db370d81485cdf75e47ca"
ENCODER = "intfloat/multilingual-e5-small"
ENCODER_REV = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
K = 5
REFUSAL = "нет данных"
DATA_URL = "https://raw.githubusercontent.com/pmenshih/tgo-course/main/assignments/05/data/"
BLOBS = {"corpus.json": "cbd4235c527454456f59b840b6fdfc3441964c64",
         "questions.json": "c17a34d5790655ffa301ac0015bbe1aff963fff6"}


def read_data(directory: Path, name: str):
    """Проверить снимок по идентификатору файла в Git, в том числе при работе без сети."""
    path = directory / name
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(DATA_URL + name, timeout=60) as response:
            data = response.read()
    blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
    if blob != BLOBS[name]:
        raise ValueError(f"{name} отличается от снимка курса e86b907. Проверьте файл и его версию.")
    if not path.exists():
        directory.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return json.loads(data)


def split_documents(documents: list[dict]) -> list[dict]:
    """Собирать целые абзацы до 120 слов, не переходя границу заголовка."""
    chunks = []
    for doc in documents:
        title, buffer = "", []

        def flush():
            if buffer:
                chunks.append({"id": len(chunks), "doc": doc["doc"],
                               "heading": title, "text": "\n\n".join(buffer)})
                buffer.clear()

        for block in re.split(r"\n\s*\n", doc["text"].strip()):
            block = block.strip()
            if block.startswith("#"):
                flush()
                title = block.lstrip("#").strip()
            elif block:
                if sum(len(p.split()) for p in buffer) + len(block.split()) > 120:
                    flush()
                buffer.append(block)
        flush()
    return chunks


def retrieve(chunks: list[dict], questions: list[str], device) -> list[dict]:
    """Поиск не получает ни ответов, ни разметки наличия ответа."""
    from transformers import AutoModel, AutoTokenizer
    from torch.nn import functional as F
    from lab02.models import e5_vectors, search

    tokenizer = AutoTokenizer.from_pretrained(ENCODER, revision=ENCODER_REV)
    encoder = AutoModel.from_pretrained(ENCODER, revision=ENCODER_REV).to(device).eval()
    passages = [f"passage: {c['heading']}\n{c['text']}" for c in chunks]
    docs = e5_vectors(passages, tokenizer, encoder, device)
    queries = e5_vectors(["query: " + q for q in questions], tokenizer, encoder, device)
    indices = search(queries, docs, k=K)
    scores = F.normalize(queries, dim=-1) @ F.normalize(docs, dim=-1).T
    return [{"top": top, "scores": scores[i, top].tolist()} for i, top in enumerate(indices)]


def measure_search(hits: list[dict], questions: list[dict], chunks: list[dict]) -> dict:
    """Сверить опорные фразы с выдачей только после поиска."""
    rows = []
    for q, hit in zip(questions, hits, strict=True):
        found = None
        if q["answerable"]:
            phrase = "".join(q["evidence"].split())
            found = any(phrase in "".join(chunks[i]["text"].split()) for i in hit["top"])
        rows.append({"id": q["id"], **hit, "hit": found})
    measured = [r["hit"] for r in rows if r["hit"] is not None]
    return {"encoder": ENCODER, "k": K, "questions": rows, "hit_rate": sum(measured) / len(measured)}


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")
