"""Перенести экспорт реальных опытов в MLflow контейнера, сохранив происхождение."""

import argparse
import json
from pathlib import Path

from mlflow import MlflowClient


def import_exports(uri: str, folders: list[Path]) -> list[dict]:
    """Не повторять source_run_id; хранить времена исходного опыта в тегах."""
    client = MlflowClient(tracking_uri=uri)
    mapping = []
    for folder in folders:
        path = folder / 'mlflow-export.json'
        if not path.is_file():
            continue
        name = 'tgo-seven-lectures' if folder.name == 'seven' else 'tgo-document-assistant'
        experiment = client.get_experiment_by_name(name)
        experiment_id = experiment.experiment_id if experiment else client.create_experiment(name)
        present = {}
        for record in client.search_runs([experiment_id]):
            present[record.info.run_id] = record.info.run_id
            if 'source_run_id' in record.data.tags and record.info.status == 'FINISHED':
                present[record.data.tags['source_run_id']] = record.info.run_id
        for source in json.loads(path.read_text(encoding='utf-8')):
            if source['run_id'] in present:
                mapping.append(dict(source_run_id=source['run_id'], imported_run_id=present[source['run_id']], already_present=True))
                continue
            tags = dict(source.get('tags', {}))
            tags.update(source_run_id=source['run_id'], imported_from=str(path.relative_to(Path(__file__).resolve().parents[2])),
                        source_start_time=str(source['start_time']), source_end_time=str(source['end_time']),
                        import_note='Копия последних значений метрик настоящего опыта; инференс при импорте не выполняется')
            tags['mlflow.runName'] = tags.get('mlflow.runName', source['run_id']) + ' [импорт]'
            run = client.create_run(experiment_id, tags=tags)
            for key, value in source['params'].items():
                client.log_param(run.info.run_id, key, value)
            for key, value in source['metrics'].items():
                client.log_metric(run.info.run_id, key, value)
            client.log_artifact(run.info.run_id, str(path), artifact_path='provenance')
            name = source.get('tags', {}).get('mlflow.runName', '')
            predictions = folder / source.get('responses_file', name + '.json')
            if folder.name == 'seven':
                client.log_artifact(run.info.run_id, str(folder / 'source-review.json'), artifact_path='review')
            if predictions.is_file():
                client.log_artifact(run.info.run_id, str(predictions), artifact_path='predictions')
            client.set_terminated(run.info.run_id, status=source['status'])
            present[source['run_id']] = run.info.run_id
            mapping.append(dict(source_run_id=source['run_id'], imported_run_id=run.info.run_id))
    return mapping


def main() -> None:
    """Импорт нужен только для просмотра готовых опытов в чистом Docker MLflow."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--uri', default='http://127.0.0.1:5000')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent / 'results'
    mapping = import_exports(args.uri, [root, root / 'main', root / 'final', root / 'seven'])
    print(json.dumps(mapping, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
