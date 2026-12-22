# -*- coding: utf-8 -*-
"""Check exact prompt variables as demanded by the ModelScope SDK.
Run: python -m unittest discover -s tests -p 'test_villager_speech_template.py' -v
"""
import string
import unittest
from unittest.mock import patch

from test_villager_phase1 import FakeReq, v, villager


def strict_sdk_format(template, values):
    placeholders = {field for _, field, _, _ in string.Formatter().parse(template) if field}
    supplied = set(values)
    if placeholders != supplied:
        raise ValueError(f"Invalid prompt schema: {placeholders ^ supplied}")
    return template.format(**values)


class TestVillagerSpeechTemplate(unittest.TestCase):
    def test_speech_reaches_model_with_strict_schema(self):
        a = villager("4号")
        calls = []
        a.llm_caller = lambda prompt: calls.append(prompt) or "我会核对玩家发言，再给出明确判断。"
        with patch.object(v, "format_prompt", strict_sdk_format):
            reply = a.interact(FakeReq(status="discuss", name="4号", round=1))
        self.assertTrue(reply.success)
        self.assertEqual(reply.result, "我会核对玩家发言，再给出明确判断。")
        self.assertEqual(len(calls), 1)
        self.assertIn("第1天", calls[0])

    def test_vote_template_keeps_its_choices(self):
        a = villager("4号")
        calls = []
        a.llm_caller = lambda prompt: calls.append(prompt) or "6号"
        with patch.object(v, "format_prompt", strict_sdk_format):
            reply = a.interact(FakeReq(status="vote", name="4号", message="2号,3号,4号,5号,6号", round=1))
        self.assertTrue(reply.success)
        self.assertEqual(reply.result, "6号")
        self.assertIn("['2号', '3号', '5号', '6号']", calls[0])

    def test_strict_mock_rejects_original_extra_field(self):
        a = villager("4号")
        context, _, _ = a._state(1)
        from villager.prompt import DESC_PROMPT
        with self.assertRaisesRegex(ValueError, "choices"):
            strict_sdk_format(DESC_PROMPT, context)


if __name__ == "__main__":
    unittest.main()
