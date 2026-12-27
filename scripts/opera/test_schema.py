import copy
import unittest

from jsonschema import Draft202012Validator

from arithmetic import distractor_warnings, warnings_for
from explain import validate
from retry_pilot import compact, expand
from review import score


class TestQA(unittest.TestCase):
    def setUp(self):
        self.q = {
            "qid": "toy",
            "options": {"A": "4", "B": "3"},
            "kcs": ["addition"],
            "answer": "A",
        }
        good = {
            "is_correct": True,
            "reasoning": "2+2=4",
            "involved_kcs": ["addition"],
            "mastery_level": {"addition": 4},
        }
        bad = copy.deepcopy(good)
        bad.update(
            is_correct=False,
            reasoning="missed one",
            mastery_level={"addition": 2},
            error_analysis={
                "error_types": [
                    {
                        "type": "Calculation Error",
                        "description": "one short",
                        "suggestion": "count again",
                    }
                ],
                "formatted_analysis": "Error_Type:[Calculation Error];Error_Description:[one short];Suggestion:[count again]",
            },
        )
        self.y = {
            "jy_question_id": "toy",
            "correct_answer": "A",
            "correct_answer_explanation": "two plus two",
            "analysis": {"option_A": good, "option_B": bad},
            "overall_analysis": "addition",
        }

    def test_malformed(self):
        validate(self.q, self.y)
        for change in [
            {"is_correct": True},
            {"involved_kcs": ["new"]},
            {"mastery_level": {"addition": 4}},
            {"mastery_level": {"addition": False}},
            {"reasoning": " "},
            {"error_analysis": None},
        ]:
            y = copy.deepcopy(self.y)
            y["analysis"]["option_B"].update(change)
            with self.assertRaises(ValueError):
                validate(self.q, y)

    def test_arithmetic(self):
        self.assertEqual(warnings_for("Max 4 (43<5)."), ["43<5"])
        self.assertEqual(warnings_for("4 + 80 = 84"), [])
        self.assertEqual(warnings_for("4 < 5"), [])
        self.assertEqual(warnings_for("80 = 4 * 20"), [])

    def test_comparisons(self):
        for text in [
            "√100 = 10",
            "12:00 - 9:00 = 3 hours",
            "18 = 2(l + 3)",
            "228 > 230 is false",
            "0.1 + 0.2 = 0.3",
        ]:
            self.assertEqual(warnings_for(text), [], text)
        self.assertEqual(warnings_for("计算得60+10=125。"), ["60+10=125"])
        self.assertEqual(warnings_for("3 < 9 < 4"), ["9 < 4"])
        self.assertEqual(warnings_for("5 × 12 = 60"), [])

    def test_pilot_warnings(self):
        for text in ["100 * 1000 = 100,000", "2÷7=0.285714...", "9/7=1 又 2/7"]:
            self.assertEqual(warnings_for(text), [])
        self.y["analysis"]["option_B"]["reasoning"] = "该结果与选项数值不匹配。"
        self.assertEqual(distractor_warnings(self.y), ["inspect diagnosis option_B"])

    def test_roundtrip(self):
        y = copy.deepcopy(self.y)
        for v in y["analysis"].values():
            del v["involved_kcs"]
            if not v["is_correct"]:
                del v["error_analysis"]["formatted_analysis"]
        Draft202012Validator(compact(self.q)).validate(y)
        self.assertEqual(expand(y), self.y)
        y["analysis"]["option_A"]["mastery_level"] = {}
        with self.assertRaises(ValueError):
            validate(self.q, expand(y))

    def test_threshold(self):
        for n in [6, 7]:
            ratings = [
                {
                    "correctness": 4,
                    "diagnosis": 4,
                    "usefulness": 4,
                    "clarity": 4,
                    "hallucination": i < n,
                }
                for i in range(100)
            ]
            result = score(ratings)
            self.assertEqual(result["score"], 4)
            self.assertEqual(result["passed"], n == 6)
