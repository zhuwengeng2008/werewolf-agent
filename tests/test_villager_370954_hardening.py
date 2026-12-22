# -*- coding: utf-8 -*-
"""Public-information-only regression inspired by room 370954.

Nothing reads role assignments or future replay events. The two rounds are
independent counterfactual snapshots; changing round one would change round two.
"""
import os
import unittest
from unittest.mock import patch

from test_villager_phase1 import FakeReq, villager

REAL_SEER_SPEECH = '我是预言家。我的查验结果是1号是狼人。今天请集中投1号。'
REAL_WOLF_DAY2 = (
    '我是5号平民。第一轮我投6号，是因为当时只有他报查杀，我担心悍跳，先压一下，'
    '现在看判断错了。1号死后，6号的查杀可信度很高。昨晚1、3双死，3号大概率被狼刀，'
    '1号可能是被毒。结合发言，2号第一轮不跟查杀，反而要求预言家补“另一个狼坑”，'
    '还直接投6号，行为很像狼或倒钩。4号今天把票指向2号，逻辑基本合理，'
    '但我也希望2号能解释第一轮为什么敢出查杀预言家。今天我先跟票2号。'
)
REAL_VILLAGER2_DAY1 = (
    '我今天先投6号。我听到6号刚才说“我是预言家。我的查验结果是1号是狼人。'
    '今天请集中投1号。”，但还没听到他给出明确的另一个狼坑。这还不是查杀；'
    '若有新的公开事实，我会据此改票。若6号出局是好人，下一轮我会优先复核4号和5号。'
)
REAL_VILLAGER2_DAY2 = (
    '我今天先投6号。上一轮6号把票投给了1号，我想听他说明这票依据什么。'
    '这还不是查杀；若有新的公开事实，我会据此改票。'
)
VOTE_HISTORY = [
    ('1号', '6号'), ('2号', '6号'), ('3号', '2号'),
    ('4号', '5号'), ('5号', '6号'), ('6号', '1号'),
]


def _base():
    a = villager('4号')
    a.perceive(FakeReq('discuss', '6号', REAL_SEER_SPEECH, round=1))
    return a


def _day2(*, include_real_votes=True, wolf_text=REAL_WOLF_DAY2, include_seer=True,
          different_5_vote=False):
    a = villager('4号')
    if include_seer:
        a.perceive(FakeReq('discuss', '6号', REAL_SEER_SPEECH, round=1))
    a.perceive(FakeReq('discuss', '2号', REAL_VILLAGER2_DAY1, round=1))
    if include_real_votes:
        for voter, target in VOTE_HISTORY:
            if different_5_vote and voter == '5号':
                target = '2号'
            a.perceive(FakeReq('vote', voter, target, round=1))
    a.perceive(FakeReq('vote_result', '6号', '投票结果：6号被投票出局', round=1))
    a.perceive(FakeReq('night_info', '', '昨晚1号、3号出局了', round=2))
    a.perceive(FakeReq('discuss', '5号', wolf_text, round=2))
    a.perceive(FakeReq('discuss', '2号', REAL_VILLAGER2_DAY2, round=2))
    return a


class TestVillager370954Hardening(unittest.TestCase):
    def test_verbatim_seer_report_and_vote_push_are_both_extracted(self):
        a = _base()
        self.assertEqual([(x['speaker'], x['target'], x['verdict'])
                          for x in a.memory.load_variable('public_seer_claims')],
                         [('6号', '1号', '狼人')])
        self.assertEqual(a.memory.load_variable('public_vote_pushes'),
                         [{'speaker': '6号', 'target': '1号', 'round': 1}])

    def test_day1_speech_and_vote_follow_coherent_public_check(self):
        a = _base()
        a.llm_caller = lambda prompt: '5号'  # Do not repeat old arbitrary choice.
        speech = a.interact(FakeReq('discuss', '4号', round=1))
        self.assertTrue(speech.success)
        self.assertIn('6号', speech.result)
        self.assertIn('查验声明', speech.result)
        self.assertIn('投1号', speech.result)
        self.assertLessEqual(len(speech.result), 210)
        vote = a.interact(FakeReq('vote', '4号', '1号,2号,3号,5号,6号', round=1))
        self.assertEqual(vote.result, '1号')
        self.assertEqual(a.suggest_vote_fallback(['1号', '2号', '3号', '5号', '6号'], 1), '1号')

    def test_fake_unopposed_role_without_matching_vote_does_not_force_model(self):
        a = villager('4号')
        a.perceive(FakeReq('discuss', '6号', '我是预言家，昨晚验1号是狼人。', round=1))
        a.llm_caller = lambda _: '5号'
        result = a.interact(FakeReq('vote', '4号', '1号,2号,3号,5号,6号', round=1))
        self.assertEqual(result.result, '5号')

    def test_two_seer_claimants_disable_coherent_fast_path(self):
        a = _base()
        a.perceive(FakeReq('discuss', '2号', '我是真预言家。昨晚验5号是狼人。今天投5号。', round=1))
        _, evidence, _ = a._state(1, ['1号', '2号', '3号', '5号', '6号'])
        self.assertIsNone(evidence['lone_plausible_seer'])
        self.assertFalse(evidence['seer_coherent_targets'])
        a.llm_caller = lambda _: '5号'
        self.assertEqual(a.interact(FakeReq('vote','4号','1号,2号,3号,5号,6号',round=1)).result, '5号')

    def test_claimant_contradicting_known_self_good_cannot_anchor(self):
        a = villager('4号')
        a.perceive(FakeReq('discuss','6号',
                           '我是预言家。我的查验结果是4号是狼人。今天请集中投4号。', round=1))
        _, evidence, _ = a._state(1, ['1号','2号','3号','5号','6号'])
        self.assertIn('6号', evidence['contradictions'])
        self.assertFalse(evidence['seer_coherent_targets'])

    def test_revoked_claim_does_not_anchor(self):
        a = _base()
        a.perceive(FakeReq('discuss', '6号', '我不是预言家，刚才是在假跳。', round=1))
        _, evidence, _ = a._state(1, ['1号', '2号','3号','5号','6号'])
        self.assertFalse(evidence['seer_coherent_targets'])

    def test_direct_report_not_transferred_from_third_party(self):
        a = villager('4号')
        a.perceive(FakeReq('discuss','5号','6号说：我是预言家。我的查验结果是1号是狼人。今天请集中投1号。',round=1))
        self.assertEqual(a.memory.load_variable('seer_role_claims'), [])
        self.assertEqual(a.memory.load_variable('public_seer_claims'), [])
        self.assertFalse(a._state(1, ['1号','2号','5号','6号'])[1]['seer_coherent_targets'])

    def test_conditional_vote_push_not_misread_as_actual(self):
        a = villager('4号')
        a.perceive(FakeReq('discuss','6号','我是预言家。我的查验结果是1号是狼人。',round=1))
        a.perceive(FakeReq('discuss','6号','如果有人能确认1号是狼，今天请集中投1号。',round=1))
        self.assertFalse(a._state(1, ['1号', '2号','3号','5号','6号'])[1]['seer_coherent_targets'])

    def test_result_without_second_verb_is_a_check_not_a_vote(self):
        a = villager('4号')
        a.perceive(FakeReq('discuss','6号','我是预言家。我的查验结果是1号狼人。',round=1))
        self.assertEqual([(c['target'], c['verdict']) for c in
                          a.memory.load_variable('public_seer_claims')], [('1号','狼人')])
        self.assertFalse(a._state(1,['1号','2号','5号','6号'])[1]['seer_coherent_targets'])

    def test_reported_seer_voice_is_not_own_check_after_self_claim(self):
        a = villager('4号')
        a.perceive(FakeReq('discuss','5号','我是预言家。',round=1))
        a.perceive(FakeReq('discuss','5号','预言家说他的查验结果是1号狼人。',round=1))
        self.assertEqual(a.memory.load_variable('public_seer_claims'), [])

    def test_day2_has_no_expired_check_vote_focus(self):
        a = _day2()
        _, evidence, _ = a._state(2, ['2号','5号'])
        self.assertEqual(evidence['lone_plausible_seer'], '6号')  # Historical, UNVERIFIED.
        self.assertEqual(evidence['seer_coherent_targets'], [])
        self.assertEqual(evidence['wolf_targets'], [])  # 1号 no longer eligible.

    def test_day2_real_public_votes_expose_double_standard(self):
        a = _day2()
        _, evidence, _ = a._state(2, ['2号','5号'])
        self.assertEqual(evidence['vote_double_standards']['5号'], ('2号',1,'6号'))
        self.assertEqual(evidence['risk_scores']['5号'], 3.0)
        a.llm_caller = lambda _: '2号'  # Cannot override strong public audit.
        speech = a.interact(FakeReq('discuss','4号', round=2)).result
        vote = a.interact(FakeReq('vote','4号','2号,5号',round=2)).result
        self.assertIn('投5号', speech)
        self.assertIn('第1轮', speech)
        self.assertEqual(vote, '5号')
        self.assertEqual(a.suggest_vote_fallback(['2号','5号'], 2), '5号')

    def test_no_votes_no_double_standard_from_speech_claims(self):
        a = _day2(include_real_votes=False)
        _, evidence, _ = a._state(2, ['2号','5号'])
        self.assertFalse(evidence['vote_double_standards'])

    def test_different_real_votes_no_double_standard(self):
        a = _day2(different_5_vote=True)
        _, evidence, _ = a._state(2, ['2号','5号'])
        self.assertFalse(evidence['vote_double_standards'])

    def test_no_seer_claim_no_hard_double_standard(self):
        a = _day2(include_seer=False)
        _, evidence, _ = a._state(2, ['2号','5号'])
        self.assertFalse(evidence['vote_double_standards'])

    def test_seer_check_reported_after_vote_cannot_rewrite_past_round(self):
        a = _day2(include_seer=False)
        a.perceive(FakeReq('discuss','6号',REAL_SEER_SPEECH,round=2))
        _, evidence, _ = a._state(2, ['2号','5号'])
        self.assertFalse(evidence['vote_double_standards'])

    def test_co_voting_without_accusation_is_not_suspicion(self):
        harmless = '我和2号第1轮都投过6号，我们都可能判断错，不能单凭这一票定2号狼人。'
        a = _day2(wolf_text=harmless)
        _, evidence, _ = a._state(2, ['2号', '5号'])
        self.assertFalse(evidence['vote_double_standards'])

    def test_citation_only_is_not_accusation(self):
        harmless = '“2号第一轮不跟查杀还投6号，像狼。”这是3号的话，我不赞同。'
        a = _day2(wolf_text=harmless)
        _, evidence, _ = a._state(2, ['2号', '5号'])
        self.assertFalse(evidence['vote_double_standards'])

    def test_vote_audit_opt_out_and_seer_opt_out(self):
        a = _day2()
        _, evidence, pushes = a._state(2, ['2号', '5号'])
        with patch.dict(os.environ, {'VILLAGER_PUBLIC_VOTE_AUDIT':'0'}):
            self.assertNotEqual(a._decide_vote('2号',['2号','5号'],evidence,pushes,'4号')[0], '5号')
            self.assertFalse(a._state(2,['2号','5号'])[1]['vote_double_standards'])
        b = _base()
        _, evidence, pushes = b._state(1, ['1号','2号','3号','5号','6号'])
        with patch.dict(os.environ, {'VILLAGER_COHERENT_SEER_VOTE':'0'}):
            self.assertEqual(b._decide_vote('5号', ['1号','2号','3号','5号','6号'], evidence, pushes,'4号')[0], '5号')

    def test_repeated_deliveries_and_vote_cache_stay_stable(self):
        a = _day2()
        for voter, target in VOTE_HISTORY:
            a.perceive(FakeReq('vote',voter,target,round=1))
        a.perceive(FakeReq('discuss','5号',REAL_WOLF_DAY2,round=2))
        _, evidence, _ = a._state(2, ['2号','5号'])
        self.assertEqual(evidence['risk_scores']['5号'], 3.0)
        a.llm_caller = lambda _: '2号'
        first = a.interact(FakeReq('vote','4号','2号,5号',round=2)).result
        second = a.interact(FakeReq('vote','4号','5号,2号',round=2)).result
        self.assertEqual(first, second)
        self.assertEqual(first, '5号')


if __name__ == '__main__':
    unittest.main()
