import unittest

from selection_feedback import diagnose_history


def check(user, answer=None, next_role="assistant"):
    turns = [{"id":"u","role":"user","content":user}]
    if answer:
        turns.append({"id":"a","role":next_role,"content":answer})
    return diagnose_history({"session_id":"test","messages":turns})["findings"]


class SelectionFeedbackTests(unittest.TestCase):
    def test_accusation_alone_is_unconfirmed(self):
        for reply,role in [(None,"assistant"),("之前用了 other 技能。","tool"),
                           ("如果描述几乎一模一样，我选了第一个。","assistant")]:
            finding = check("为什么没用sheet-export这个技能？",reply,role)[0]
            self.assertEqual(finding["confidence"],"user_report")
            self.assertIsNone(finding["actual_skill_use"])
            self.assertFalse(finding["automatic_revision"])
        self.assertEqual(check("如果没有用sheet-export这个技能，会怎么样？"),[])

    def test_metadata_confusion_requires_both_clues(self):
        user = "为什么没用chart-tool这个技能？"
        for response in ("描述几乎一模一样。", "我选了第一个。","描述完全不同，我选了第一个。"):
            self.assertEqual(check(user,response)[0]["kind"],"selection_challenged")
        row = check(user,"这两个技能描述几乎一模一样，我选择了第一项。")[0]
        self.assertEqual(row["kind"],"reported_catalog_ambiguity")
        self.assertEqual([e["role"] for e in row["evidence"]],["user","assistant","assistant"])
        self.assertIsNone(row["causal_attribution"])

    def test_affirmation_and_reported_switch(self):
        user = "为什么没用table-a这个技能？"
        row = check(user,"我用的是 table-a 技能。")[0]
        self.assertEqual(row["kind"],"reported_use_disputes_challenge")
        self.assertIsNone(row["actual_skill_use"])
        row = check(user,"之前用了 `table-b` 技能。下次要用 `table-a` 技能。")[0]
        self.assertEqual(row["reported_earlier_skill"],"table-b")
        self.assertNotIn("reported_later_skill",row)


if __name__ == "__main__":
    unittest.main()
