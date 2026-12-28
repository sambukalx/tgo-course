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


NO_SEARCH = (
    'Ответь на вопрос кратко, одним фактом без пояснений. Верни одну строку JSON '
    '{"answer":"ответ","source":null}. Если точный ответ неизвестен, верни '
    '{"answer":"нет данных","source":null}.'
)
WITH_SEARCH = (
    'Ты извлекаешь один факт из справочных текстов. Ответь на вопрос по-русски. '
    'Проверь, что совпадают название объекта, свойство и единицы измерения. '
    'Используй только данные из одного фрагмента. Верни одну строку JSON '
    '{"answer":"краткий ответ","source":1}. Укажи номер источника в source. '
    'Внутри answer допускаются слова, числа и единицы измерения без формул и разметки. '
    'Если нужного факта нет или ответ неясен, верни {"answer":"нет данных","source":null}.'
)


def prompt(tokenizer, question: str, passages: list[dict] | None = None) -> str:
    """У проверки остается один источник, инструкция и вопрос сохраняются."""
    if passages:
        context = "\n\n".join(f"[{i}] {p['heading']}\n{p['text']}" for i, p in enumerate(passages, 1))
        user = f"Фрагменты курса:\n{context}\n\nВопрос: {question}"
    else:
        user = question
    messages = [{"role": "system", "content": WITH_SEARCH if passages else NO_SEARCH},
                {"role": "user", "content": user}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)


def parse(raw: str) -> tuple[str | None, int | None]:
    """Принять первый JSON-объект. Невалидный ответ не превращаем в отказ."""
    start = raw.find("{")
    if start < 0:
        return None, None
    try:
        # Внутри строки ответа могут быть формулы с фигурными скобками.
        record, _ = json.JSONDecoder().raw_decode(raw, start)
    except json.JSONDecodeError:
        return None, None
    answer, source = record.get("answer"), record.get("source")
    if type(answer) not in (str, int, float) or not str(answer).strip():
        return None, None
    return str(answer).strip(), source if type(source) is int else None


def normalize(value: str) -> str:
    return "".join(ch for ch in value.lower().replace("ё", "е") if ch.isalnum())


def refused(answer: str | None) -> bool:
    return bool(answer) and "нетданных" in normalize(answer)


def agree(first: str, second: str | None) -> bool:
    if not second or refused(second):
        return False
    a, b = normalize(first), normalize(second)
    return bool(a and b) and (a in b or b in a)


def outcome(q: dict, answer: str | None) -> str:
    if refused(answer):
        return "refusal_wrong" if q["answerable"] else "refusal_correct"
    if answer and q["answerable"] and any(normalize(a) in normalize(answer) for a in q["answers"]):
        return "correct"
    return "fabricated"


def shares(questions: list[dict], answers: list) -> dict:
    counts = Counter(outcome(q, a) for q, a in zip(questions, answers, strict=True))
    known = sum(q["answerable"] for q in questions)
    return {"correct": counts["correct"] / known, "fabricated": counts["fabricated"] / len(questions),
            "refusal_correct": counts["refusal_correct"] / (len(questions) - known),
            "refusal_wrong": counts["refusal_wrong"] / known, "invalid": sum(not a for a in answers)}


def verify_metrics(rows: list[dict], questions: list[dict]) -> dict:
    checked = [(row["verdict"] == "нет", outcome(q, row["rag"]) == "fabricated")
               for q, row in zip(questions, rows, strict=True) if row["verdict"]]
    tp = sum(mark and wrong for mark, wrong in checked)
    flagged, errors = sum(m for m, _ in checked), sum(w for _, w in checked)
    return {"checked": len(checked), "flagged": flagged, "precision": tp / flagged if flagged else None,
            "recall": tp / errors if errors else None, "rejected_correct": flagged - tp,
            "missed_fabricated": errors - tp}


def generate(model, tokenizer, text: str) -> str:
    import torch

    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.inference_mode():
        output = model.generate(**ids, max_new_tokens=64, do_sample=False, use_cache=True,
                                temperature=None, top_p=None, top_k=None, pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(output[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)


def answer_question(question, passages, ask, tokenizer, count_tokens):
    """Генерация не получает эталон. Время и токены третьего режима включают оба вызова."""
    def call(context):
        text = prompt(tokenizer, question, context)
        tokens = count_tokens(text)
        start = time.perf_counter()
        raw = ask(text)
        return raw, tokens, time.perf_counter() - start

    raw0, n0, t0 = call(None)
    raw, n, t = call(passages)
    answer0, _ = parse(raw0)
    answer, source = parse(raw)
    repeated, extra, delay, verdict = "", 0, 0.0, ""
    if answer and not refused(answer):
        if source is not None and 1 <= source <= len(passages):
            repeated, extra, delay = call([passages[source - 1]])
        verdict = "да" if agree(answer, parse(repeated)[0]) else "нет"
    row = dict(no_search=answer0, rag=answer, rag_source=source, verdict=verdict,
               rag_verified=REFUSAL if verdict == "нет" else answer,
               raw_no_search=raw0, raw_rag=raw, raw_verifier=repeated)
    return row, [(n0, t0), (n, t), (n + extra, t + delay)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--data", type=Path, default=Path(os.environ.get("LAB_DATA") or HERE / "data"))
    parser.add_argument("--output", type=Path, default=HERE / "artifacts")
    parser.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from lab02.models import choose_device, count_tokens

    torch.set_num_threads(args.threads)
    device = choose_device()
    chunks = split_documents(read_data(args.data, "corpus.json")["documents"])
    questions = read_data(args.data, "questions.json")[:10 if args.fast else 40]
    hits = retrieve(chunks, [q["question"] for q in questions], device)
    retrieval = measure_search(hits, questions, chunks)
    print(f"Фрагментов {len(chunks)}, доля попаданий {retrieval['hit_rate']:.3f}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REV)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=MODEL_REV,
                                                dtype=torch.float32, attn_implementation="sdpa").to(device).eval()
    rows, costs = [], []
    for q, hit in zip(questions, hits, strict=True):
        documents = [chunks[i] for i in hit["top"]]
        answer, cost = answer_question(q["question"], documents, lambda text: generate(model, tokenizer, text),
                                       tokenizer, count_tokens)
        rows.append({"id": q["id"], "answerable": int(q["answerable"]), **answer})
        costs.append(cost)
        print(f"Вопрос {q['id']}/{len(questions)}, генерация {cost[0][1] + cost[2][1]:.1f} с", flush=True)

    modes = {}
    for i, key in enumerate(("no_search", "rag", "rag_verified")):
        modes[key] = shares(questions, [row[key] for row in rows])
        modes[key]["prompt_tokens"] = sum(cost[i][0] for cost in costs) / len(rows)
        modes[key]["sec_per_question"] = sum(cost[i][1] for cost in costs) / len(rows)
    metrics = dict(model=MODEL, encoder=ENCODER, fast=args.fast, k=K, n_questions=len(rows),
                   n_unanswerable=sum(not q["answerable"] for q in questions), n_chunks=len(chunks),
                   modes=modes, verifier=verify_metrics(rows, questions), device=str(device))
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "chunks.json", chunks)
    write_json(args.output / "retrieval.json", retrieval)
    write_json(args.output / "metrics.json", metrics)
    with (args.output / "answers.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
