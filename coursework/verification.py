"""Дословные опоры для ответа. Нумерация фрагментов в выдаче идёт с единицы."""

import re
from collections import Counter
import math


def grounded(text: str, source: int, documents: list[dict]) -> bool:
    """Принять только непустую цитату из конкретного доступного фрагмента."""
    return (type(source) is int and 1 <= source <= len(documents)
            and bool(text.strip()) and text in documents[source - 1]['text'])


def terms(text: str) -> set[str]:
    """Сохранить числа и термины, ослабить влияние русских окончаний."""
    ignored = {'как','что','для','при','или','чем','это','так','его','она','тем','тот','где',
               'какой','какая','какое','какие','почему','зачем','через','какую','какого','каком','каковы','означает','обозначают','нужен','чего','будет','завтра','точный','указан','состоит','такой','имеет','формуле','курс','автора','приводит','делают','сколько','работает','является','номер','если','когда','который',
               'какова','каков','сколько','каким','такая','каких','такое','называется',
               'приводит','делает','нужно','нужна','только','материалах','курса','лекции','заметке'}
    words = re.findall(r'[a-zа-я0-9_]+', text.lower().replace('ё', 'е'))
    return {w[:5] if len(w) > 5 and re.fullmatch('[а-я]+', w) else w
            for w in words if w not in ignored and (len(w) >= 3 or w.isdigit() or w in {'q','k','v'})}


def passages(text: str) -> list[str]:
    """Выделить предложения. Для коротких определений учитывать и заголовки."""
    result = []
    for line in text.splitlines():
        if line.startswith(('|---', chr(96)*3, '---')) or not line.strip():
            continue
        if line.startswith('## '):
            heading = re.sub(r'^#+\s*(?:\d+\.\s*)?', '', line)
            if len(heading) >= 16 and (':' in heading or ' это ' in heading or ' дает ' in heading):
                result.append(heading)
            continue
        for sentence in re.split(r'(?<=[.!?])\s+(?=[А-ЯЁA-Z0-9«*])', line):
            sentence = sentence.strip()
            if 15 <= len(sentence) <= 460 and not sentence.endswith((',', ' и', ' в')):
                result.append(sentence)
    return result


def candidates(question: str, docs: list[dict], limit: int = 5) -> list[dict]:
    """Отобрать дословные предложения по редким общим словам и заголовку."""
    query = terms(question)
    options = []
    for number, doc in enumerate(docs, 1):
        if doc['section'].casefold().startswith(('литература', 'упражнения', 'ссылки')):
            continue
        for sentence in passages(doc['text']):
            options.append((number, sentence, terms(sentence)))
    freq = Counter(w for _, _, keys in options for w in keys)
    ranked = []
    for number, text, keys in options:
        matches = query & keys
        heading = docs[number-1]['section']
        overlap = sum(1 + math.log((len(options)+1)/(freq[w]+1)) for w in matches)
        score = overlap + .55 * len(query & terms(heading)) + .45 / number
        if text in heading and len(matches) >= 1:
            score += 1.5
        if not matches and not (query & terms(heading)):
            continue
        if not matches and text.startswith(('$$', '|')):
            continue
        if text.endswith(':') or text.startswith(('$$', '|')):
            score -= .9
        if len(text) > 310:
            score -= .6
        ranked.append((score, number, text))
    result, seen = [], set()
    for _, number, text in sorted(ranked, key=lambda x: -x[0]):
        if text in seen:
            continue
        result.append(dict(text=text, source=number))
        seen.add(text)
        if len(result) >= limit:
            break
    return result


def check_claims(question: str, proposed: list[dict], docs: list[dict], judge) -> list[dict]:
    """Для каждой цитаты независимо проверить опору и запросить оценку релевантности."""
    checks = []
    for item in proposed:
        text, index = item['text'], item['source']
        quote_ok = grounded(text, index, docs)
        query = terms(question)
        # Одного случайно общего слова с длинным вопросом недостаточно.
        context = terms(docs[index-1]['text']) if quote_ok else set()
        topical = terms(text) | (terms(docs[index-1]['section']) if quote_ok else set())
        related = bool(query & topical) and len(query & context) >= min(2, len(query))
        if not quote_ok:
            verdict, cost = 'NO_SOURCE', 0
        else:
            verdict, cost = judge(question, text, docs[index-1]['section'])
        relevant = related and bool(re.fullmatch(r'YES[.!]?', verdict.strip(), re.I))
        accepted = quote_ok and relevant
        reason = ('Цитата подтверждена' if accepted else
                  'Нет такой цитаты в указанном источнике' if not quote_ok else
                  'Недостаточно общих терминов с вопросом' if not related else
                  'Фрагмент не даёт прямого ответа на вопрос')
        checks.append(dict(text=text, source=index, quote_ok=quote_ok, supported=accepted,
                           verdict=verdict, related=related, reason=reason, tokens=cost))
    return checks
