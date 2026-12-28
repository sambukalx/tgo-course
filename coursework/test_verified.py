"""Проверки источников, отказов и независимости утверждений."""

import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace
import threading
from coursework.engine import CourseAssistant
from coursework.verification import grounded, check_claims, candidates


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.docs = [dict(section='Оптимизация', text='Параметры на каждом шаге притягиваются к нулю.'),
                     dict(section='Данные', text='Параметры отчёта выбирает пользователь.')]

    def test_source_is_required_and_must_match(self):
        text = self.docs[0]['text']
        self.assertTrue(grounded(text, 1, self.docs))
        for index in (0, 2, 3, -1, True):
            self.assertFalse(grounded(text, index, self.docs))
        self.assertFalse(grounded('', 1, self.docs))

    def test_changed_fact_does_not_change_history(self):
        old = [{'section': 'Объём', 'text': 'В наборе 40 вопросов.'}]
        claim = 'В наборе 40 вопросов.'
        self.assertTrue(grounded(claim, 1, old))
        current = [dict(old[0], text='В наборе 41 вопрос.')]
        self.assertFalse(grounded(claim, 1, current))
        self.assertTrue(grounded(claim, 1, old))

    def test_no_judgement_for_missing_quote(self):
        judge = Mock()
        result = check_claims('Что такое оптимизация?', [dict(text='Выдуманная фраза', source=1)], self.docs, judge)
        judge.assert_not_called()
        self.assertFalse(result[0]['supported'])

    @patch('coursework.engine.PROMPT_VERSION', 'quotes-v3')
    def test_one_of_two_claims_accepted(self):
        assistant = CourseAssistant.__new__(CourseAssistant)
        assistant.lock = threading.Lock()
        assistant.index = SimpleNamespace(signature='fixture', search=lambda *_: self.docs)
        assistant._choose = Mock(side_effect=[[('1', .6), ('2', .3), ('0', .1)], [('YES', .9), ('NO', .1)], [('NO', .9), ('YES', .1)]])
        result = assistant.ask('Куда притягиваются параметры?', 2)
        self.assertEqual(len(result['checks']), 2)
        self.assertIn(self.docs[0]['text'], result['answer'])
        self.assertNotIn(self.docs[1]['text'], result['answer'])
        self.assertEqual(result['unsupported_claims'], [self.docs[1]['text']])
        self.assertEqual(result['generated_tokens'], 3)
        self.assertFalse(result['refused'])

    def test_one_shared_word_is_not_enough(self):
        quote = 'На экзамене этого не будет сверх того, что было на слайдах.'
        docs = [dict(section='О курсе', text=quote)]
        checked = check_claims('В какой аудитории пройдёт экзамен?',
                               [dict(text=quote, source=1)], docs, lambda *_: ('YES', 1))
        self.assertFalse(checked[0]['supported'])
        self.assertFalse(checked[0]['related'])

    def test_bibliography_does_not_replace_an_explanation(self):
        docs = [dict(section='Литература', text='Decoupled Weight Decay Regularization.')]
        self.assertEqual(candidates('Что означает weight decay?', docs), [])

    def test_unknown_verdict_fails_closed(self):
        found = candidates('Параметры', self.docs)
        checks = check_claims('Параметры', found, self.docs, lambda *_: ('YES or NO', 3))
        self.assertTrue(checks)
        self.assertFalse(any(c['supported'] for c in checks))


if __name__ == '__main__':
    unittest.main()
