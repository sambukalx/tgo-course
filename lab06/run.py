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


# Тот же формат для всех весов. В поле answer ожидается одна строка
# обычного текста. Фигурные скобки в ней допустимы только как Unicode-экранирование.
ANSWER_GRAMMAR = r"""
root ::= "{" ws "\"answer\"" ws ":" ws answer ws "," ws "\"source\"" ws ":" ws source ws "}"
answer ::= "\"" ([^"\\{}\x00-\x1f] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F]{4}))* "\""
source ::= "null" | [1-5]
ws ::= [ \t]*
""".strip()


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


def stream_answer(url: str, text: str) -> tuple[str, str, float, float]:
    """Отсчет от отправки до первого непустого фрагмента и до конца потока."""
    from datetime import datetime, timezone
    import time
    from urllib.request import Request, urlopen

    data = dict(prompt=text, n_predict=64, temperature=0, stream=True, cache_prompt=False,
                grammar=ANSWER_GRAMMAR)
    request = Request(url + "/completion", data=json.dumps(data, ensure_ascii=False).encode(),
                      headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
    pieces = []
    first = None
    finished = False
    started = datetime.now(timezone.utc).isoformat()
    start = time.perf_counter()
    with urlopen(request, timeout=180) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            body = line[5:].strip()
            if body == b"[DONE]":
                finished = True
                break
            event = json.loads(body)
            if "error" in event:
                raise RuntimeError(f"Ошибка генерации - {event['error']}")
            piece = event.get("content", "")
            if piece:
                if first is None:
                    first = time.perf_counter()
                pieces.append(piece)
            if event.get("stop"):
                finished = True
    total = time.perf_counter() - start
    if first is None or not finished:
        raise RuntimeError("Сервер вернул пустой или незавершенный поток")
    return "".join(pieces), started, first - start, total


def run_variant(executable, weights, name, prepared, port, version):
    """Запустить отдельный сервер, выполнить прогрев и остановить свой процесс даже при ошибке."""
    import socket
    import subprocess
    import threading
    import time
    from urllib.request import urlopen
    import psutil
    from lab02.models import count_tokens

    url = f"http://127.0.0.1:{port}"
    with socket.socket() as test:
        try:
            test.bind(("127.0.0.1", port))
        except OSError as error:
            raise RuntimeError(f"Локальный порт {port} занят. Выберите другой через --port.") from error
    command = [executable, "--model", str(weights), "--host", "127.0.0.1", "--port", str(port),
               "--ctx-size", str(CONTEXT), "--parallel", "1", "--cache-ram", "0"]
    process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    done = threading.Event()
    peak = 0

    def monitor():
        nonlocal peak
        try:
            server = psutil.Process(process.pid)
            while not done.is_set():
                peak = max(peak, server.memory_info().rss)
                done.wait(.05)
        except psutil.NoSuchProcess:
            return

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    results = []
    try:
        until = time.monotonic() + 180
        while time.monotonic() < until:
            if process.poll() is not None:
                raise RuntimeError(f"llama-server завершился при загрузке {weights.name}, код {process.returncode}")
            try:
                with urlopen(url + "/health", timeout=2) as response:
                    if response.status == 200:
                        break
            except OSError:
                time.sleep(.25)
        else:
            raise TimeoutError("llama-server не подтвердил готовность за 180 секунд")

        for i, (qid, hit, text, length) in enumerate([prepared[0], *prepared]):
            if process.poll() is not None:
                raise RuntimeError("Сервер неожиданно завершился")
            raw, started, ttft, total = stream_answer(url, text)
            answer, source = parse(raw)
            results.append(dict(variant=name, id=qid, warmup=i == 0, started=started, top=hit["top"],
                                scores=hit["scores"], prompt_tokens=length, output_tokens=count_tokens(raw),
                                ttft_sec=ttft, total_sec=total, raw=raw, answer=answer, source=source))
            print(f"{name} {i}/{len(prepared)}, первый токен {ttft:.3f} с, всего {total:.3f} с", flush=True)
    finally:
        done.set()
        thread.join()
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
    if peak <= 0:
        raise RuntimeError("Нет замера памяти процесса llama-server")
    # Метаданные прогона хранятся один раз, чтобы --fast работал без весов и без старого metrics.json.
    results[0]["measurement"] = dict(server=version, file=weights.name, file_bytes=weights.stat().st_size,
                                     rss_bytes=peak)
    return results


def prerequisites(server: str, directory: Path):
    import shutil
    import subprocess

    executable = shutil.which(server)
    if not executable:
        raise FileNotFoundError("Не найден llama-server. Передайте путь через --server или LAB_SERVER.")
    files = {v: directory / f"qwen3-0.6b-{v}.gguf" for v in VARIANTS}
    missing = [p.name for p in files.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError("Не найдены собственные файлы GGUF - " + ", ".join(missing))
    output = subprocess.run([executable, "--version"], capture_output=True, timeout=30, check=True)
    lines = (output.stdout + output.stderr).decode("utf-8", errors="replace").strip().splitlines()
    version = next((line for line in lines if "version" in line.lower()), None)
    if not version:
        raise RuntimeError("Не удалось определить версию llama-server")
    return executable, files, version.strip()


def prepare(data: Path, questions: list[dict], threads: int):
    """Сформировать входы один раз для всех вариантов. Ответы и эталоны на сервер не уходят."""
    import torch
    from transformers import AutoTokenizer
    from lab02.models import count_tokens
    from lab05.run import MODEL_REV, prompt, retrieve, split_documents

    torch.set_num_threads(threads)
    chunks = split_documents(read_data(data, "corpus.json")["documents"])
    hits = retrieve(chunks, [q["question"] for q in questions], torch.device("cpu"))
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REV)
    inputs = []
    for q, hit in zip(questions, hits, strict=True):
        text = prompt(tokenizer, q["question"], [chunks[i] for i in hit["top"]])
        length = count_tokens(text)
        if length + 64 > CONTEXT:
            raise ValueError(f"Вопрос {q['id']} превышает бюджет контекста")
        inputs.append((q["id"], hit, text, length))
    return inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast", action="store_true", help="пересчитать сохраненный журнал без модели")
    parser.add_argument("--data", type=Path, default=Path(os.environ.get("LAB_DATA") or HERE / "data"))
    parser.add_argument("--output", type=Path, default=HERE / "artifacts")
    parser.add_argument("--server", default=os.environ.get("LAB_SERVER", "llama-server"))
    parser.add_argument("--models", type=Path, default=HERE / "models")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()
    journal = args.output / "requests.jsonl"
    try:
        if args.fast:
            rows = read_journal(journal)
        else:
            exe, paths, version = prerequisites(args.server, args.models)
        questions = read_data(args.data, "questions.json")
        if not args.fast:
            inputs = prepare(args.data, questions, args.threads)
            rows = []
            for name in VARIANTS:
                rows.extend(run_variant(exe, paths[name], name, inputs, args.port, version))
        metrics = summarize(rows, questions)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.fast:
        with journal.open("w", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    write_json(args.output / "metrics.json", metrics)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
