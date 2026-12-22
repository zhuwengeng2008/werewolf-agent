"""E07-S: narrow private drafting-note redaction, no new model calls."""
import pathlib
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'werewolf'))
from agent_build_sdk.model.werewolf_model import AgentReq
from witch.witch_agent import WitchAgent, _strip_private_witch_draft_note, _direct_speech_signals


class WitchDraftPrivacyTests(unittest.TestCase):
    def agent(self):
        w = WitchAgent('offline-test')
        w.perceive(AgentReq(status='start', name='1号', round=1, role='witch'))
        return w

    def test_exact_draft_note(self):
        old = '我作为女巫视角（此处不透露身份，仅以逻辑回应），认为5号的票型可疑。'
        self.assertEqual(_strip_private_witch_draft_note(old), '我认为5号的票型可疑。')

    def test_variants(self):
        for before, after in (
            ('但我作为女巫身份(这里不公开我的身份),判断4号值得关注。', '但我判断4号值得关注。'),
            ('因此，我作为女巫视角（不暴露身份，只从公开证据分析），倾向投3号。', '因此，我倾向投3号。'),
            ('请听证据。但是我 作为 女巫 视角（本段不揭露自身身份），认为2号的说法有漏洞。', '请听证据。但是我认为2号的说法有漏洞。'),
        ):
            with self.subTest(before=before):
                self.assertEqual(_strip_private_witch_draft_note(before), after)
                self.assertEqual(_strip_private_witch_draft_note(after), after)

    def test_unmodified_contexts(self):
        note = '我作为女巫视角（此处不透露身份，仅以逻辑回应），认为5号可疑。'
        for text in (
            '3号说：' + note, '如果' + note, '并非' + note,
            '“' + note + '”是别人说的。', '「' + note + '」', '『' + note + '』', '"' + note + '"',
            '3号说我应该参考这种表述，' + note,
            '我作为女巫视角，认为5号可疑。', '我是女巫，昨晚救了2号。',
            '我作为平民视角（此处不透露身份），认为5号可疑。',
            '我作为女巫视角（不透露身份），请大家核对票型。',
            '5号说女巫不能暴露身份，我认为他是在提醒大家。',
            '昨天我投4号，今天改投3号。', '', None,
        ):
            with self.subTest(text=text):
                self.assertEqual(_strip_private_witch_draft_note(text), text)

    def test_preserves_other_text_and_vote_signals(self):
        clean = '昨晚平安夜。请听2号发言。我认为5号有问题。今天我投5号。'
        dirty = clean.replace('我认为', '我作为女巫视角（此处不透露身份，仅以逻辑回应），认为')
        actual = _strip_private_witch_draft_note(dirty)
        self.assertEqual(actual, clean)
        self.assertEqual(_direct_speech_signals(actual), _direct_speech_signals(clean))

    def test_real_role_model_output_and_vote(self):
        w = self.agent()
        dirty = '昨晚平安夜。我作为女巫视角（此处不透露身份，仅以逻辑回应），认为4号有问题。今天我投4号。'
        with patch.object(w, 'llm_caller', return_value=dirty) as call:
            r = w.interact(AgentReq(status='discuss', round=1, role='witch'))
            self.assertTrue(r.success)
            self.assertEqual(r.result, '昨晚平安夜。我认为4号有问题。今天我投4号。')
            self.assertEqual(call.call_count, 1)
        self.assertEqual(w._speech_plans[1]['target'], '4号')
        r = w.interact(AgentReq(status='vote', round=1, message='1号,2号,3号,4号,5号,6号', role='witch'))
        self.assertTrue(r.success)
        self.assertEqual(r.result, '4号')

    def test_existing_guard_still_active(self):
        w = self.agent()
        dirty = '我作为女巫视角（不透露身份），认为4号可疑。我昨晚救了2号。'
        with patch.object(w, 'llm_caller', return_value=dirty):
            r = w.interact(AgentReq(status='discuss', round=1, role='witch'))
        self.assertTrue(r.success)
        self.assertNotIn('我昨晚救了', r.result)
        self.assertNotIn('女巫视角', r.result)

    def test_ordinary_model_output_unchanged(self):
        w = self.agent()
        ordinary = '请核对发言和票型。我认为3号有问题，今天投3号。'
        with patch.object(w, 'llm_caller', return_value=ordinary) as call:
            r = w.interact(AgentReq(status='discuss', round=1, role='witch'))
        self.assertTrue(r.success)
        self.assertEqual(r.result, ordinary)
        self.assertEqual(call.call_count, 1)

    def test_late_reply_cannot_enter_new_game(self):
        w = self.agent()
        def late(*args, **kwargs):
            w.perceive(AgentReq(status='start', name='2号', round=1, role='witch'))
            return '我作为女巫视角（此处不透露身份），认为4号有问题。'
        with patch.object(w, 'llm_caller', side_effect=late):
            r = w.interact(AgentReq(status='discuss', round=1, role='witch'))
        self.assertFalse(r.success)
        self.assertEqual(w._name(), '2号')
        self.assertEqual(w._speech_plans, {})


if __name__ == '__main__':
    unittest.main()
