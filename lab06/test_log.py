"""Проверки формата и расчета задержек без загрузки модели."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lab06.run import percentile95, read_journal, summarize
from lab05.run import agree, parse, refused


class TestLog(unittest.TestCase):
    def test_p95_order_statistic(self):
        self.assertEqual(percentile95([11, 3, 7, 1]), 11)
        self.assertEqual(percentile95(list(range(40, 0, -1))), 38)

    def test_missing_data(self):
        with self.assertRaisesRegex(FileNotFoundError, "полный прогон"):
            read_journal(Path(__file__) / "missing.jsonl")
        with self.assertRaisesRegex(ValueError, "три варианта"):
            summarize([], [])

    def test_source_has_to_be_an_integer(self):
        self.assertEqual(parse('{"answer": 42, "source": true}'), ("42", None))
        self.assertEqual(parse('{"answer": false}'), (None, None))
        self.assertEqual(parse('{"answer": "  ", "source": 2}'), (None, None))

    def test_comparison(self):
        self.assertTrue(agree("Ёлка-1", "елка 1."))
        self.assertFalse(agree("ответ", "..."))
        self.assertFalse(agree("нет", "нет данных"))
        self.assertTrue(refused("Нет   данных!"))
        self.assertFalse(refused(None))


if __name__ == "__main__":
    unittest.main()
