import unittest

from instruct_embed import query, INSTRUCTION


class StaticInputs(unittest.TestCase):
    def test_no_student_context(self):
        item = dict(
            stem="一加一", options={"A": "二", "B": "三"}, answer="A", kcs=["加法"]
        )
        for whole in (False, True):
            plain = query(item, whole, False)
            self.assertEqual("正确答案 A" in plain, whole)
            self.assertEqual("B. 三" in plain, whole)
            self.assertEqual("加法" in plain, whole)
            for guide in (False, True):
                value = query(item, whole, guide)
                self.assertEqual(
                    value,
                    query(dict(item, uid="x", response=0, choice="B"), whole, guide),
                )
                self.assertEqual(
                    value,
                    f"Instruct: {INSTRUCTION}\nQuery: {plain}" if guide else plain,
                )
        self.assertEqual(query(item, False, False), item["stem"])
