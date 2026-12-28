"""Проверка сохранённых ответов и сверки по источникам, без обращения к модели."""

import hashlib
import json
import math
from pathlib import Path

from coursework.eval.evaluate_current import HERE, dataset, metrics, score

FOLDER = HERE / 'results' / 'seven'


def digest(path: Path) -> str:
    """Отпечаток файла в репозитории."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect_run(path: Path, notes: dict, params: dict) -> dict:
    """Проверить привязку вопроса, ответа, оценки и разбора к одной записи."""
    data = dataset()
    items = json.loads(path.read_bytes())
    if params['dataset_sha256'] != hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest():
        raise ValueError('Изменились вопросы или эталоны')
    if len(items) != len(data) or len(items) != int(params['n']):
        raise ValueError('Пропуски в результатах')
    reviewed = set()
    for item, ref in zip(items, data):
        key = ref['id']
        response = item['response']
        config = response['config']
        if any(item[k] != ref[k] for k in ('id', 'question', 'unanswerable')):
            raise ValueError(f'Вопрос не совпал с эталоном {key}')
        if (str(config['top_k']) != params['top_k'] or config['prompt_version'] != params['prompt']
                or config['corpus_sha256'] != params['corpus_sha256'] or not config['verify']):
            raise ValueError(f'Изменились настройки {key}')
        if any(item[k] != v for k, v in score(ref, response).items()):
            raise ValueError(f'Не совпала повторная оценка {key}')
        accepted = [c for c in response['checks'] if c['supported']]
        if bool(accepted) == response['refused']:
            raise ValueError(f'Не согласованы ответ и отказ {key}')
        if not accepted:
            continue
        note = notes[key]
        if (note['answer_sha256'] != hashlib.sha256(response['answer'].encode()).hexdigest()
                or note['label'] not in ('supported', 'partial', 'irrelevant', 'unsupported')
                or not note['reason'].strip()):
            raise ValueError(f'Нужно повторить сверку {key}')
        reviewed.add(key)
    if reviewed != set(notes):
        raise ValueError('Изменилась выборка принятых ответов')
    result = metrics(items)
    count = sum(note['label'] == 'unsupported' for note in notes.values())
    result.update(source_review_hallucinations=count,
                  source_review_hallucination_rate=count/len(notes) if notes else None)
    return result


def verify(folder: Path = FOLDER) -> list[dict]:
    """Пересчитать показатели и сопоставить с выгрузкой MLflow."""
    runs = json.loads((folder / 'mlflow-export.json').read_bytes())
    reviews = json.loads((folder / 'source-review.json').read_bytes())
    if len({r['run_id'] for r in runs}) != len(runs) or len(runs) < 2:
        raise ValueError('Нужны разные прогоны')
    if {r['responses_file'] for r in runs} != set(reviews):
        raise ValueError('Набор проверок не совпадает с выгрузкой')
    for record in runs:
        name = record['responses_file']
        path = folder / name
        if record['status'] != 'FINISHED' or digest(path) != record['responses_sha256']:
            raise ValueError(f'Нарушена целостность {name}')
        results = inspect_run(path, reviews[name], record['params'])
        for key, value in results.items():
            if value is not None and not math.isclose(value, record['metrics'][key], abs_tol=1e-10):
                raise ValueError(f'Расхождение {name} по {key}')
    return runs


if __name__ == '__main__':
    for run in verify():
        m = run['metrics']
        print(run['responses_file'], f"верно {m['accuracy']:.1%}, отказ на неизвестное "
              f"{m['correct_refusal_rate']:.1%}, галлюцинации по сверке "
              f"{m['source_review_hallucination_rate']:.1%}")
