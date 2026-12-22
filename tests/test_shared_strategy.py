# -*- coding: utf-8 -*-
"""No external SDK/model required. Run: python -m unittest discover -s tests -v"""
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1] / 'werewolf'
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared_strategy import (ALL_WORLDS, SeatJournal, SharedStrategy,
                             _clean_speech, _settlement)


class TestRulesAndEvidence(unittest.TestCase):
    def setUp(self):
        self.book = SharedStrategy()
        self.book.ingest('villager', 'start', '1号', '', 1)

    def add(self, status, name='', text='', round_number=1, role='villager'):
        self.book.ingest(role, status, name, text, round_number)

    def test_all_180_assignments(self):
        self.assertEqual(len(ALL_WORLDS), 180)

    def test_own_villager_has_60_worlds(self):
        worlds, _, _ = self.book._states['villager'].possibilities(1)
        self.assertEqual(len(worlds), 60)

    def test_own_seer_has_30_worlds(self):
        self.add('start', '1号', role='seer')
        worlds, _, _ = self.book._states['seer'].possibilities(1)
        self.assertEqual(len(worlds), 30)

    def test_own_witch_has_30_worlds(self):
        self.add('start', '1号', role='witch')
        worlds, _, _ = self.book._states['witch'].possibilities(1)
        self.assertEqual(len(worlds), 30)

    def test_wolf_with_one_system_teammate_has_12(self):
        self.add('start', '1号', '队友是2号', role='wolf')
        worlds, _, _ = self.book._states['wolf'].possibilities(1)
        self.assertEqual(len(worlds), 12)

    def test_wolf_with_ambiguous_teammates_not_hard(self):
        self.add('start', '1号', '2号和3号一起讨论', role='wolf')
        journal = self.book._states['wolf']
        self.assertIsNone(journal.teammate)
        self.assertEqual(len(journal.possibilities(1)[0]), 60)

    def test_wolf_team_id_never_in_public_shared_context(self):
        self.add('start', '1号', '你的队友是2号', role='wolf')
        message = self.book.summarize('wolf', 'discuss', 1)
        self.assertNotIn('开局确认另一名狼人=2号', message)
        self.assertIn('公开身份叙事', message)
        private = self.book.summarize('wolf', 'wolf_speech', 1)
        self.assertIn('开局确认另一名狼人=2号', private)

    def test_verified_seer_check_reduces_worlds(self):
        self.add('start', '1号', role='seer')
        self.add('skill_result', '2号', '【2号】是【狼人】', role='seer')
        journal = self.book._states['seer']
        worlds, checks, _ = journal.possibilities(1)
        self.assertLess(len(worlds), 30)
        self.assertEqual(checks['2号'], '狼人')
        self.assertTrue(all(w['2号'] == 'wolf' for w in worlds))

    def test_skill_result_from_other_role_not_a_seer_check(self):
        self.add('skill_result', '2号', '【2号】是【狼人】')
        self.assertEqual(len(self.book._states['villager'].possibilities(1)[0]), 60)

    def test_public_seer_claim_never_hard_fact(self):
        self.add('discuss', '3号', '我是预言家，验2号是狼人')
        self.assertEqual(len(self.book._states['villager'].possibilities(1)[0]), 60)

    def test_seer_verified_memory_supplements_nameless_host_receipt(self):
        self.add('start', '1号', role='seer')
        self.add('skill_result', '', '2号是狼人', role='seer')
        text = self.book.summarize('seer', 'discuss', 1,
                                   trusted_checks={'2号': '狼人'})
        self.assertIn('本人已核实查验：2号=狼人', text)
        self.assertIn('12种', text)

    def test_trusted_memory_conflict_never_forces_a_side(self):
        self.add('start', '1号', role='seer')
        self.add('skill_result', '2号', '【2号】是【狼人】', role='seer')
        worlds, checks, conflicts = self.book._states['seer'].possibilities(
            1, {'2号': '好人'})
        self.assertEqual(len(worlds), 30)
        self.assertNotIn('2号', checks)
        self.assertIn('2号', conflicts)

    def test_public_speech_latest_duplicate_keeps_latest_provenance(self):
        self.add('discuss', '4号', '我还在考虑', round_number=1)
        self.add('discuss', '4号', '我还在考虑', round_number=2)
        text = self.book.summarize('villager', 'vote', 2)
        self.assertIn('4号/R2', text)
        self.assertNotIn('4号/R1', text)

    def test_wolf_private_team_speech_never_public_quote(self):
        self.add('start', '1号', '队友为2号', role='wolf')
        self.add('wolf_speech', '2号', '私聊计划：今晚刀4号', role='wolf')
        text = self.book.summarize('wolf', 'discuss', 1)
        self.assertNotIn('私聊计划', text)

    def test_null_check_is_not_true_check(self):
        self.add('start', '1号', role='seer')
        self.add('skill_result', '', 'null是好人', role='seer')
        self.assertEqual(len(self.book._states['seer'].possibilities(1)[0]), 30)

    def test_check_with_wrong_official_name_not_true(self):
        self.add('start', '1号', role='seer')
        self.add('skill_result', '4号', '【2号】是【狼人】', role='seer')
        self.assertEqual(len(self.book._states['seer'].possibilities(1)[0]), 30)

    def test_conflicting_checks_not_hard(self):
        self.add('start', '1号', role='seer')
        self.add('skill_result', '2号', '【2号】是【狼人】', role='seer')
        self.add('skill_result', '2号', '【2号】是【好人】', role='seer')
        worlds, checks, conflicts = self.book._states['seer'].possibilities(1)
        self.assertEqual(len(worlds), 30)
        self.assertEqual(checks, {})
        self.assertEqual(conflicts, ('2号',))

    def test_card_noise_result_never_infers_real_role(self):
        self.add('card_noise_result', '', '3号=狼人')
        self.assertEqual(len(self.book._states['villager'].possibilities(1)[0]), 60)

    def test_empty_speech_placeholder_exact_only(self):
        for text in ('', 'null', 'None', ' UNDEFINED '):
            self.assertFalse(_clean_speech(text))
        self.assertTrue(_clean_speech('3号说null不是答案'))

    def test_source_label_prevents_self_claim_transplant(self):
        self.add('discuss', '4号', '3号说：我是预言家，验2号是狼人')
        self.add('night_info', '', '平安夜')
        text = self.book.summarize('villager', 'vote', 1)
        self.assertIn('4号/R1', text)
        self.assertIn('3号说：我是预言家', text)
        self.assertIn('玩家发言', text)
        self.assertNotIn('本人真实查验：2号=狼人', text)

    def test_repeated_deliveries_do_not_inflate_evidence(self):
        self.add('discuss', '4号', '我是预言家')
        self.add('discuss', '4号', '我是预言家')
        self.assertEqual(len(self.book._states['villager'].events), 1)

    def test_same_text_other_round_is_new_event(self):
        self.add('discuss', '4号', '我暂不确定', 1)
        self.add('discuss', '4号', '我暂不确定', 2)
        self.assertEqual(len(self.book._states['villager'].events), 2)

    def test_first_night_alive_is_full_start(self):
        journal = self.book._states['villager']
        self.assertEqual(len(journal.alive(1, 'skill')), 6)
        self.assertEqual(len(journal.alive(1, 'night')), 6)

    def test_first_day_requires_night_info(self):
        journal = self.book._states['villager']
        self.assertIsNone(journal.alive(1, 'vote'))
        self.add('night_info', '','平安夜')
        self.assertEqual(len(journal.alive(1, 'vote')), 6)

    def test_missing_prior_vote_not_silently_full(self):
        self.add('night_info', '', '1号出局')
        self.add('night_info', '', '平安夜', round_number=2)
        self.assertIsNone(self.book._states['villager'].alive(2, 'vote'))

    def test_stage_correct_no_future_death_leak(self):
        self.add('night_info', '', '2号出局')
        journal = self.book._states['villager']
        self.assertEqual(len(journal.alive(1, 'night')), 6)
        self.assertEqual(len(journal.alive(1, 'vote')), 5)

    def test_night_and_vote_result_reconstruct_alive(self):
        self.add('night_info', '', '2号出局', 1)
        self.add('vote_result', '3号', '3号被投票出局', 1)
        self.assertEqual(self.book._states['villager'].alive(2, 'skill'),
                         frozenset({'1号', '4号', '5号', '6号'}))

    def test_conflicting_host_notices_leave_alive_unknown(self):
        self.add('night_info', '', '2号出局')
        self.add('night_info', '', '3号出局')
        self.assertIsNone(self.book._states['villager'].alive(1, 'vote'))

    def test_complex_host_notice_not_assumed_peace(self):
        self.add('night_info', '', '昨晚有人疑似出局')
        self.assertIsNone(self.book._states['villager'].alive(1, 'vote'))

    def test_settlement_parsing(self):
        self.assertEqual(_settlement('night_info', '', '昨晚2号、3号出局了'), frozenset(('2号', '3号')))
        self.assertEqual(_settlement('vote_result', '3号', '3号被投票出局'), frozenset(('3号',)))
        self.assertIsNone(_settlement('vote_result', '4号', '3号被投票出局'))

    def test_final_vote_only_after_settlement(self):
        self.add('vote', '3号', '2号')
        self.assertEqual(self.book._states['villager'].completed_votes(2, 'vote'), [])
        self.add('vote_result', '2号', '2号被投票出局')
        self.assertEqual(self.book._states['villager'].completed_votes(2, 'vote'), [(1, {'3号': '2号'})])

    def test_conflicted_vote_target_not_counted(self):
        self.add('vote', '3号', '2号')
        self.add('vote', '3号', '4号')
        self.add('vote_result', '2号', '2号被投票出局')
        self.assertEqual(self.book._states['villager'].completed_votes(2, 'vote'), [])

    def test_one_public_text_per_seat_and_distinct_latest(self):
        self.add('discuss', '4号', '甲')
        self.add('discuss', '4号', '乙')
        self.add('discuss', '4号', '丙')
        speeches = self.book._states['villager'].public_speeches(1, 'vote')
        self.assertEqual([e.text for e in speeches['4号']], ['乙', '丙'])

    def test_no_future_public_speech_in_night(self):
        self.add('discuss', '4号', '下一晚不应该看这句话', round_number=2)
        self.assertNotIn('不应该看这句话', self.book.summarize('villager', 'skill', 2))

    def test_restarted_game_is_isolated(self):
        self.add('discuss', '3号', '我是预言家')
        self.add('start', '2号', '新的比赛')
        text = self.book.summarize('villager', 'discuss', 1)
        self.assertNotIn('我是预言家', text)
        self.assertIn('本人2号', text)

    def test_reset_clears_all_roles(self):
        self.book.reset()
        self.assertEqual(self.book.summarize('villager', 'vote', 1), '')

    def test_role_isolation(self):
        self.add('start', '2号', '队友4号', role='wolf')
        self.add('wolf_speech', '4号', '今晚刀3号', role='wolf')
        self.assertNotIn('今晚刀3号', self.book.summarize('villager', 'discuss', 1))

    def test_bounded_summary_keeps_guard_and_task(self):
        self.add('night_info', '', '平安夜')
        for seat in ('2号', '3号', '4号', '5号', '6号'):
            self.add('discuss', seat, 'ABCDE' * 95)
        text = self.book.summarize('villager', 'vote', 1, max_chars=1400)
        self.assertLessEqual(len(text), 1400)
        self.assertIn('【边界】', text)
        self.assertIn('【本次任务】', text)

    def test_unknown_role_or_phase_has_no_summary(self):
        self.assertEqual(self.book.summarize('unknown', 'vote', 1), '')
        self.assertEqual(self.book.summarize('villager', 'secret', 1), '')

    def test_fallback_no_own_state(self):
        other = SharedStrategy()
        self.assertEqual(other.summarize('seer', 'vote', 1), '')


if __name__ == '__main__':
    unittest.main()
