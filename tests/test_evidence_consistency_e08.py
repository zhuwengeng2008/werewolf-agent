"""E08 real field grammar and continuing-day count boundary regressions."""
import hashlib
import pathlib
import sys
import unittest
from itertools import combinations

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'werewolf'))
from public_evidence import _extract_seer_claims
from shared_strategy import SharedStrategy, SEATS, ALL_WORLDS
from canonical_evidence import collect

FIELD = ('6号:我是预言家，昨晚验2号，2号好人。平安夜大概率是女巫救刀，'
         '狼可能刀我或刀金水附近。1号首置位最易藏刀控场，我投1号，请大家跟我集中投1。今晚验5。')


def rows(text, speaker='6号', previous=False):
    return _extract_seer_claims(speaker,text,1,previously_claimed=previous)


def checks(text, speaker='6号', previous=False):
    return {(r['target'],r['verdict']) for r in rows(text,speaker,previous)}


def four_alive(role='witch', seat='5号'):
    b=SharedStrategy()
    b.ingest(role,'start',seat,'',1)
    b.ingest(role,'night_info','','昨晚平安夜',1)
    b.ingest(role,'vote_result','','投票结果：平票，无人出局',1)
    b.ingest(role,'night_info','','昨晚1号、2号出局了',2)
    return b


class TestReportE08(unittest.TestCase):
    def test_exact_field_376831(self):
        self.assertEqual(rows(FIELD),[dict(speaker='6号',target='2号',verdict='好人',round=1,
              confidence='explicit',source=hashlib.sha256(('1|6号|'+__import__('unicodedata').normalize('NFKC',FIELD)).encode()).hexdigest()[:12])])

    def test_all_seat_permutations_and_both_verdicts(self):
        for s in SEATS:
            for t in SEATS:
                if s==t:continue
                for v in ('好人','狼人'):
                    with self.subTest(s=s,t=t,v=v):
                        self.assertEqual(checks(f'{s}:我是预言家，昨晚验{t}，{t}{v}。',s),{(t,v)})
                        self.assertEqual(checks(f'本人昨夜查验{t}，{t}{v}。',s,True),{(t,v)})

    def test_role_claim_split_delivery_and_past_only(self):
        self.assertEqual(checks('昨晚验2号，2号好人。',previous=True),{('2号','好人')})
        self.assertEqual(checks('昨晚验2号，2号好人。'),set())
        self.assertEqual(checks('我是预言家，明晚验2号，2号好人。'),set())
        self.assertEqual(checks('我是预言家，第一夜验2号，2号狼人。'),{('2号','狼人')})

    def test_attribution_and_uncertainty(self):
        samples=[
            '我是预言家，3号说：昨晚验2号，2号好人。',
            '我是预言家。我听见：昨晚验2号，2号好人。',
            '我是预言家，3号昨晚验2号，2号好人。',
            '我是预言家。“昨晚验2号，2号好人。”',
            '我是预言家，假如昨晚验2号，2号好人。',
            '我是预言家，昨晚没验2号，2号好人。',
            '我是预言家，昨晚验2号，3号好人。',
            '我是预言家，昨晚验2号，2号好人吗？',
            '我是预言家，昨晚验2号，2号好人还是狼人？',
            '我是预言家，昨晚验2号，2号好人是假话。',
            '我是预言家，昨晚验2号，2号可能是好人。',
            '我是预言家，昨晚验2号，2号好人的话我就投3号。',
            '我是预言家，昨晚验2号，2号好人。本人不是预言家。',
            '3号:我是预言家，昨晚验2号，2号好人。',
            '我是预言家，昨晚验6号，6号好人。',
        ]
        # Some older grammar accepts some ambiguous variants already; this
        # test is only for negative cases that are unambiguously absent.
        for text in samples:
            with self.subTest(text=text):
                self.assertEqual(checks(text),set())

    def test_existing_verdicts_and_provenance(self):
        self.assertEqual(checks('我是预言家。昨晚查验2号是狼人。3号对跳预言家并查杀5号。'),{('2号','狼人')})
        self.assertEqual(checks('我是预言家。昨晚验2号，2号好人。昨晚验2号，2号好人。'),{('2号','好人')})
        self.assertEqual(checks('我是预言家。昨晚验2号，2号好人。查验结果是3号狼人。'),{('2号','好人'),('3号','狼人')})

    def test_shared_consumers_keep_claim_soft(self):
        for role in ('villager','seer','witch'):
            b=SharedStrategy();b.ingest(role,'start','4号','',1);b.ingest(role,'night_info','','平安夜',1)
            before=b._states[role].possibilities(1)[0]
            b.ingest(role,'discuss','6号',FIELD,1)
            b.ingest(role,'discuss','6号',FIELD,1)
            j=b._states[role];e=collect(j)
            self.assertEqual({(r.speaker,r.target,r.value) for r in e.claims if r.kind=='check_claim'}, {('6号','2号','好人')})
            self.assertEqual(before,j.possibilities(1)[0])


class TestCensusE08(unittest.TestCase):
    def test_exact_field_376927(self):
        b=four_alive();j=b._states['witch'];old=j.possibilities(2)
        for phase in ('discuss','vote'):
            msg=b.summarize('witch',phase,2)
            self.assertIn('正常继续对局的人数约束：1狼/3好',msg)
            self.assertNotIn('0狼/4好',msg);self.assertNotIn('2狼/2好',msg)
            self.assertIn('不指认具体玩家',msg)
        self.assertEqual(old,j.possibilities(2))

    def test_three_survivors_and_role_variants(self):
        for role in ('villager','witch','seer','wolf'):
            b=four_alive(role);b.ingest(role,'vote_result','3号','3号被投票出局',2);b.ingest(role,'night_info','','平安夜',3)
            self.assertIn('1狼/2好',b.summarize(role,'vote',3))
            self.assertNotIn('2狼/1好',b.summarize(role,'vote',3))

    def test_not_applied_to_last_words_or_stale_actions(self):
        for status,name,msg,rnd in [('vote','4号','5号',2),('vote_result','4号','4号被投票出局',2),('result','','好人阵营获胜',2),('night_info','','平安夜',3)]:
            b=four_alive();b.ingest('witch',status,name,msg,rnd)
            self.assertNotIn('正常继续对局的人数约束',b.summarize('witch','discuss',2))
        b=four_alive();self.assertNotIn('正常继续对局的人数约束',b.summarize('witch','discuss',2,last_words=True))
        self.assertNotIn('正常继续对局的人数约束',b.summarize('witch','skill',2))

    def test_incomplete_conflicting_and_dead_self(self):
        b=four_alive();b.ingest('witch','night_info','','昨晚3号出局了',2)
        self.assertNotIn('正常继续对局的人数约束',b.summarize('witch','vote',2))
        b=SharedStrategy();b.ingest('witch','start','5号','',1);b.ingest('witch','night_info','','昨晚1号、2号出局了',2)
        self.assertIn('完整存活名单未由连续',b.summarize('witch','vote',2))
        b=four_alive(seat='1号');self.assertNotIn('正常继续对局的人数约束',b.summarize('witch','vote',2))

    def test_conflicting_trusted_seer_checks_no_invented_identity(self):
        b=four_alive('seer');msg=b.summarize('seer','vote',2,trusted_checks={'1号':'狼人','2号':'狼人'})
        self.assertIn('与正常继续对局人数不相容',msg)
        self.assertNotIn('正常继续对局的人数约束：1狼',msg)

    def test_exhaustive_rule_semantics(self):
        # Compare every board to the referee's actual terminal rule (two wolves,
        # parity loss or zero wolves victory). No hidden labels enter a journal.
        for count in (3,4):
            for alive in combinations(SEATS,count):
                nonterminal=[w for w in ALL_WORLDS if 0<sum(w[s]=='wolf' for s in alive)<len(alive)/2]
                self.assertTrue(nonterminal)
                self.assertEqual({sum(w[s]=='wolf' for s in alive) for w in nonterminal},{1})

if __name__=='__main__':unittest.main()
