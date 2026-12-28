"""Две оценки на семи лекциях. История предыдущего издания хранится отдельно."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import math
import re
import statistics
import time

from coursework.cli import request

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent.parent
DEFAULT_TRACKING = 'http://127.0.0.1:5000'
EXPERIMENT = 'tgo-seven-lectures'


def dataset() -> list[dict]:
    """Использовать неизменную базовую выборку и отдельные вопросы новых лекций."""
    rows = []
    for name in ('dataset.json', 'extra.json'):
        items = json.loads((HERE / name).read_bytes())
        for row in items:
            if row['unanswerable']:
                if row['keywords'] or row['source']:
                    raise ValueError(f"Проверьте вопрос {row['id']}")
            else:
                origin = (PROJECT / row['source']).read_text(encoding='utf-8')
                if row['evidence'] not in origin or not row['keywords']:
                    raise ValueError(f"Нет опоры для {row['id']}")
            rows.append(row)
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Номера вопросов повторяются')
    return rows


def score(row: dict, response: dict) -> dict:
    """Сверить содержание с эталоном и независимо найти выданные цитаты в файлах."""
    known = not row['unanswerable']
    ok = not response['refused'] and all(re.search(k, response['answer'], re.I) for k in row['keywords'])
    retrieved = any(s['source'] == row['source'] and s['section'] == row['section']
                    for s in response['sources']) if known else None
    references = []
    for check in response['checks']:
        if not check['supported']:
            continue
        i = check['source']
        docs = response['sources']
        if type(i) is not int or not 1 <= i <= len(docs):
            references.append(False)
            continue
        src = docs[i-1]
        text = (PROJECT / src['source']).read_text(encoding='utf-8')
        references.append(bool(check['text']) and check['text'] in src['text'] and check['text'] in text)
    rendered = '\n'.join(f"{c['text']} [{c['source']}]" for c in response['checks'] if c['supported'])
    missing = (not references or not all(references) or rendered != response['answer']) if not response['refused'] else None
    return dict(correct=bool(ok if known else response['refused']), retrieved_gold=retrieved,
                unsupported=missing)


def metrics(items: list[dict]) -> dict:
    """Отдельно показать верные ответы, отказы, опору на источники и задержки."""
    known = [r for r in items if not r['unanswerable']]
    unknown = [r for r in items if r['unanswerable']]
    accepted = [r for r in items if not r['response']['refused']]
    times = sorted(r['http_seconds'] for r in items)
    return dict(accuracy=sum(r['correct'] for r in items) / len(items),
                answerable_accuracy=sum(r['correct'] for r in known) / len(known),
                correct_refusal_rate=sum(r['correct'] for r in unknown) / len(unknown),
                retrieval_recall=sum(r['retrieved_gold'] for r in known) / len(known),
                accepted=len(accepted), unsupported_quotes=sum(r['unsupported'] for r in accepted),
                unsupported_quote_rate=sum(r['unsupported'] for r in accepted) / len(accepted) if accepted else None,
                accepted_wrong=sum(not r['correct'] for r in accepted),
                rejected_claims=sum(len(r['response']['unsupported_claims']) for r in items),
                http_mean=statistics.mean(times), http_p95=times[math.ceil(.95 * len(times))-1],
                http_max=max(times), generated_tokens=sum(r['response']['generated_tokens'] for r in items))


def save(path: Path, value) -> None:
    """Писать результаты в UTF-8. В именах файлов нет адресов машины."""
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                    encoding='utf-8', newline='\n')


def run(url: str, tracking: str, output: Path, ks: list[int]) -> None:
    """Записать новые опыты в MLflow и сохранить ответы для проверки."""
    import mlflow

    data = dataset()
    health = request(url + '/health')
    assert health['prompt_version'] in ('quotes-v3', 'quotes-v4') and health['device'] == 'cpu'
    assert len(health['documents']) == 7 and health['model_params'] <= 4_000_000_000
    assert health['embedding_params'] <= 600_000_000
    output.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    mlflow.set_tracking_uri(tracking)
    mlflow.set_experiment(EXPERIMENT)
    for k in ks:
        path = output / f'k{k}.json'
        if path.exists():
            raise FileExistsError(f'Выберите новый каталог для результатов. Уже есть {path.name}')
        params = dict(top_k=k, verify=True, model=health['model'], revision=health['model_revision'],
                      embedding='intfloat/multilingual-e5-small', device=health['device'], temperature=0,
                      prompt=health['prompt_version'], implementation_sha256=health['implementation_sha256'],
                      dataset_sha256=digest, corpus_sha256=health['corpus_sha256'], n=len(data),
                      chunks=health['chunks'], documents=len(health['documents']), selection_max=1, claim_max=1)
        items = []
        with mlflow.start_run(run_name=f"{health['prompt_version']}-k{k}") as experiment:
            mlflow.log_params(params)
            for i, row in enumerate(data, 1):
                started = datetime.now(timezone.utc).isoformat()
                begin = time.perf_counter()
                response = request(url+'/ask', dict(question=row['question'], top_k=k, verify=True))
                elapsed = time.perf_counter()-begin
                if response['config']['corpus_sha256'] != health['corpus_sha256']:
                    raise RuntimeError('Индекс изменился во время эксперимента')
                entry = dict(id=row['id'], question=row['question'], unanswerable=row['unanswerable'],
                             started=started, http_seconds=elapsed, response=response, **score(row, response))
                items.append(entry)
                print(f"k={k} {i}/{len(data)} {row['id']} {elapsed:.2f} с, верно {entry['correct']}, отказ {response['refused']}", flush=True)
                with (output / f'k{k}.pending').open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps(entry, ensure_ascii=False)+'\n')
            if health['implementation_sha256'] != request(url+'/health')['implementation_sha256']:
                raise RuntimeError('Сборка изменилась во время опыта')
            results = metrics(items)
            mlflow.log_metrics({key: value for key, value in results.items() if value is not None})
            save(path, items)
            mlflow.log_artifact(str(path), artifact_path='responses')
            run_id = experiment.info.run_id
        saved = mlflow.MlflowClient().get_run(run_id)
        save(output / f'run-k{k}.json', dict(run_id=run_id, status=saved.info.status,
             start_time=saved.info.start_time, end_time=saved.info.end_time,
             params=saved.data.params, metrics=saved.data.metrics,
             responses_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        print(k, results, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8000')
    parser.add_argument('--tracking-uri', default=DEFAULT_TRACKING)
    parser.add_argument('--output', type=Path, default=HERE.parent/'state'/'repeated')
    parser.add_argument('--k', nargs='+', type=int, choices=range(1,6), default=[1,3])
    args = parser.parse_args()
    run(args.url, args.tracking_uri, args.output, args.k)
