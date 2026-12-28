import unittest

from tasks.gsm8k import GSM8K


class TestGSM8KScoring(unittest.TestCase):
    def setUp(self):
        # The parser and metrics do not require loading any benchmark data.
        self.task = GSM8K.__new__(GSM8K)

    def test_parse_grouped_numbers(self):
        for response, expected in [
            ("1000 + 200 = 1200. Final answer: 1,200", "1200"),
            ("Final answer: 12,345,678", "12345678"),
            ("Final answer: -1,234.5", "-1234.5"),
            ("Final answer: $1,234.50", "1234.50"),
        ]:
            with self.subTest(response=response):
                self.assertEqual(self.task.parse_response(response), expected)

    def test_preserve_ungrouped_number_extraction(self):
        for response, expected in [
            ("The answer is -12.5", "-12.5"),
            ("Final answer: .5", ".5"),
            ("We had 1, 2, 3", "3"),
            ("No answer", None),
        ]:
            with self.subTest(response=response):
                self.assertEqual(self.task.parse_response(response), expected)

    def test_grouped_answer_is_scored_against_normalized_gold(self):
        prediction = self.task.parse_response("Final answer: 1,200")
        # problem_solving.yaml removes commas from the reference number.
        self.assertEqual(
            self.task.compute_metrics([prediction], ["1200"]),
            {"accuracy_strict-match": 1.0, "accuracy_flexible-extract": 1.0},
        )
