"""Real replay-inspired public-evidence decisions; mock SDK, no provider calls."""
import unittest
from unittest.mock import patch
from test_villager_phase1 import FakeReq, v, villager


class TestDistilledVillagerEvidence(unittest.TestCase):
    def rehydrate_370577(self):
        a = villager('4号')
        speeches = [
            ('6号', '我是普通村民。5号遗言有道理，现在别急着定票，先听1号和4号。'),
            ('1号', '昨晚5号走了。我在出手与否间做了选择。若必须投票，我先盯4号。'),
            ('2号', '我是2号预言家，昨晚查验1号，1号是好人。我无查杀，今天不盲投。'),
            ('3号', '我是3号村民。2号报预言家验1号好人。必须投票的话，我先投1号。'),
        ]
        for sp, text in speeches:
            a.perceive(FakeReq('discuss', sp, text, round=1))
        return a

    def test_370577_pushes_and_checks_are_separately_attributed(self):
        a = self.rehydrate_370577()
        self.assertEqual([(c['speaker'], c['target'], c['verdict'])
                          for c in a.memory.load_variable('public_seer_claims')],
                         [('2号', '1号', '好人')])
        self.assertIn({'speaker': '3号', 'target': '1号', 'round': 1},
                      a.memory.load_variable('public_vote_pushes'))
        self.assertNotIn('3号', [c['speaker'] for c in a.memory.load_variable('seer_role_claims')])

    def test_370577_evidence_fallback_is_specific_not_fabricated(self):
        a = self.rehydrate_370577()
        msg = a.safe_timeout_speech()
        self.assertIn('2号自称预言家', msg)
        self.assertIn('3号主张投1号', msg)
        self.assertIn('尚未证实', msg)
        self.assertLessEqual(len(msg), 210)
        self.assertNotIn('3号是狼人', msg)

    def test_370577_no_model_vote_does_not_default_to_claimed_gold(self):
        a = self.rehydrate_370577()
        a.llm_caller = lambda prompt: None
        vote = a.interact(FakeReq('vote','4号','1号,2号,3号,4号,6号',round=1))
        self.assertTrue(vote.success)
        self.assertEqual(vote.result, '3号')
        self.assertEqual(a.suggest_vote_fallback(['1号','2号','3号','6号'],1), '3号')

    def test_normal_model_can_override_unverified_gold(self):
        a = self.rehydrate_370577()
        a.llm_caller = lambda prompt: '1号'
        vote = a.interact(FakeReq('vote','4号','1号,2号,3号,4号,6号',round=1))
        self.assertEqual(vote.result, '1号')

    def test_spoofed_role_quote_never_becomes_official_gold(self):
        a = villager('4号')
        a.perceive(FakeReq('discuss', '3号', '2号说：我是预言家，昨晚查验1号是好人。'))
        self.assertEqual(a.memory.load_variable('seer_role_claims'), [])
        self.assertEqual(a.memory.load_variable('public_seer_claims'), [])

    def test_speech_reaches_model_with_action_card_and_strict_template(self):
        from test_villager_speech_template import strict_sdk_format
        a = self.rehydrate_370577()
        prompts = []
        a.llm_caller = lambda prompt: prompts.append(prompt) or '暂关注3号对1号金水说法的质疑。'
        with patch.object(v, 'format_prompt', strict_sdk_format):
            reply = a.interact(FakeReq('discuss','4号',round=1))
        self.assertTrue(reply.success)
        self.assertIn('3号', prompts[0])
        self.assertIn('可核对的公开争点', prompts[0])
        self.assertIn('暂关注3号', reply.result)

    def test_empty_model_speech_uses_sourced_fallback(self):
        a = self.rehydrate_370577()
        a.llm_caller = lambda _: None
        reply = a.interact(FakeReq('discuss','4号',round=1))
        self.assertTrue(reply.success)
        self.assertIn('3号主张投1号', reply.result)

    def test_absent_specific_evidence_does_not_fabricate_suspect(self):
        a = villager('4号')
        speech = a.safe_timeout_speech()
        self.assertIn('尚未', speech)
        self.assertNotIn('我先投3号', speech)

    def test_fallback_gold_opt_out_reverts_legacy(self):
        a = self.rehydrate_370577()
        a.llm_caller = lambda _: None
        with patch.dict('os.environ', {'VILLAGER_FALLBACK_SOFT_GOLD': '0'}):
            vote = a.interact(FakeReq('vote', '4号', '1号,2号,3号,4号,6号',round=1))
        self.assertIn(vote.result, {'1号','2号','3号','6号'})


if __name__ == '__main__':
    unittest.main()
