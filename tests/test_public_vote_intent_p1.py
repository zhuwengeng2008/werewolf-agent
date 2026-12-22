"""Public vote-intent regression; only visible speech, never replay roles."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'werewolf'))
from vote_utils import public_vote_intent

# Extracted from the emitted public speech in the two R04 P1 villager replays.
OFF_SPEECH = ('目前只有票向，无官方查验。暂按两种狼坑比较：若3是狼，4/5/6至少有一狼带队冲票；'
              '若4是狼，3可能是被冲好人，1或是在真投狼。因4/5/6三人无具体理由同投3，风险更集中。'
              '暂定主票3，但不认定3是狼。改判条件：3能给出可核对的发言或身份逻辑，'
              '或有人报出主持人可认证查验且与票型不矛盾；否则维持。反对我的不因此自动是狼。')
SHADOW_SPEECH = ('我是2号平民。目前无官方查验或女巫回执，不能把自述当事实。暂定主票3：'
                 '可核对点是4、5、6都归票3，而3无有效正文，信息缺口最大。备选4：4主动带票，1又投4。'
                 '改判条件：若3补出可核对发言或票型解释，或4、5、6归票理由互相矛盾，则转投4；'
                 '若1给不出投4依据，也先票3。反对我的不自动狼。')

class TestPublicVoteIntentP1(unittest.TestCase):
    def test_replayed_public_speech(self):
        for text in (OFF_SPEECH, SHADOW_SPEECH):
            with self.subTest(text=text):
                self.assertEqual(public_vote_intent(text), '3号')

    def test_number_variations(self):
        for text, expected in (
            ('暂定主票３。', '3号'), ('我的主票是 ５ 号。', '5号'),
            ('主票：2，备选4。', '2号'), ('我今天先投4。', '4号'),
            ('我今天投3号。若有新证据再改。', '3号'),
            ('我今天投3号。改投4号。', '4号'),
            ('昨天我投3号，今天我投2号。', '2号'),
            ('我投3号，不投4号。', '3号'),
            ('我投3号。取消主票3号，改投4号。', '4号'),
            ('我投3号。若有反证，我改投4号。', '3号'),
            ('我投3号，若有新证据我再改票。', '3号'),
            ('我投3号。3号已经出局，改投4号。', '4号'),
            ('3号说："我投4号"。我今天投5号。', '5号'),
            ('主票3，备选4；我现在改投5。', '5号'),
        ):
            with self.subTest(text=text):
                self.assertEqual(public_vote_intent(text), expected)

    def test_abstain_on_unsafe_or_ambiguous_intent(self):
        for text in (
            '3号建议投4号。', '3号表示主票4。', '3号的主票是4号。',
            '我不建议投3号。', '我不再投3号。', '我不能投3号。',
            '我否认主票3号。', '“我今天投3号”是别人说的。',
            '如果3号是狼，我会投4号。', '若有反证；我改投4号。',
            '我投3号，前提是他没有报验。', '我投3号如果他没有报验。',
            '主票3或4。', '主票3号、4号。', '主票3/4。', '主票3号，4号。',
            '我投3号或者投4号。', '我投3号，我投4号。',
            '我投3号。取消主票3号。', '我投3号。今天不再投3号。',
            '我投3号。撤回主票。', '昨天主票3号。', '上一轮我投3号。',
            '我投30号。', '我投3票。', '主票3人。', '我还没有决定投3号。',
            '备选主票3号。', '可能我会投3号。', '我不确定是否投3号。',
            '我投3号。现在不投3号了。', '我今天投3号。暂时不投3号了。',
            '3号说：我投4号。今天建议投5号。', '我投3号或我改投4号。',
            '我今天投3号，若3号是狼才投。', '我投3号。改投4号，除非4号有可靠报验。',
            '我投3号，除非他有新证据。', '我投3号。前提是有人查杀他。',
            '我不是建议投3号。', '我没有建议投3号。', '我不认为应该归票3号。',
            '我今天投3号。今天不投了。', '我投3号。撤回之前的主票。',
            '建议投3号吗？', '我今天投3号。现在不建议投3号了。',
        ):
            with self.subTest(text=text):
                self.assertIsNone(public_vote_intent(text))

    def test_explicit_round_reference(self):
        self.assertIsNone(public_vote_intent('第1天我投3号。', round_no=2))
        self.assertIsNone(public_vote_intent('第一轮我投3号。', round_no=2))
        self.assertEqual(public_vote_intent('第1天我投3号。今天我投4号。', round_no=2), '4号')
        self.assertEqual(public_vote_intent('第2天我倾向投3。', round_no=2), '3号')

    def test_all_seat_permutations(self):
        for seat in range(1, 7):
            self.assertEqual(public_vote_intent(f'暂定主票{seat}。'), f'{seat}号')
            for other in range(1, 7):
                if other == seat:
                    continue
                with self.subTest(seat=seat, other=other):
                    self.assertEqual(public_vote_intent(f'主票{seat}，备选{other}。'), f'{seat}号')
                    self.assertEqual(public_vote_intent(f'主票{seat}。改投{other}。'), f'{other}号')
                    self.assertIsNone(public_vote_intent(f'主票{seat}或{other}。'))
                    self.assertIsNone(public_vote_intent(f'{seat}号建议投{other}。'))
                    self.assertIsNone(public_vote_intent(f'主票{seat}。不投{seat}了。'))

if __name__ == '__main__':
    unittest.main()
