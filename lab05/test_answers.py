"""Пограничные случаи проверки с одним источником."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lab05.run import agree, parse, shares, split_documents


class TestAnswers(unittest.TestCase):
    def test_formula_in_json_string(self):
        raw = 'Ответ: {"answer": "1.3 × 10^{23}", "source": 2}'
        self.assertEqual(parse(raw), ("1.3 × 10^{23}", 2))
        self.assertEqual(parse('{"answer": "оборвано"'), (None, None))

    def test_long_block_and_heading(self):
        paragraph = "слово " * 125
        doc = {"doc": "notes", "text": "# Вводная\n\nКоротко.\n\n" + paragraph + "\n\n# Итоги\n\nКонец."}
        pieces = split_documents([doc])
        self.assertEqual([len(c["text"].split()) for c in pieces], [1, 125, 1])
        self.assertEqual([c["heading"] for c in pieces], ["Вводная", "Вводная", "Итоги"])

    def test_refusal_invalid_and_wrong_answer(self):
        q = dict(answerable=True, answers=["E5"])
        unknown = dict(answerable=False, answers=[])
        actual = shares([q, q, q, unknown, unknown], ["e-5", "нет данных", None, "нет данных", "42"])
        self.assertEqual(actual, dict(correct=1/3, fabricated=2/5, refusal_correct=1/2,
                                      refusal_wrong=1/3, invalid=1))
        self.assertFalse(agree("123", "нет данных (123)"))


if __name__ == "__main__":
    unittest.main()
