"""Offline regression for the witch's own-speech -> vote evidence ledger.

The SDK is replaced in an isolated child process.  No API keys, model calls,
HTTP requests, replay-hidden roles, or third-party game libraries are needed.
"""
import os
import pathlib
import subprocess
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]

SCRIPT = r'''
import logging, os, sys, types


def mod(name):
    m = types.ModuleType(name)
    sys.modules[name] = m
    if '.' in name:
        parent, attr = name.rsplit('.', 1)
        setattr(sys.modules[parent], attr, m)
    return m

for name in ('agent_build_sdk', 'agent_build_sdk.model', 'agent_build_sdk.model.roles',
             'agent_build_sdk.model.werewolf_model', 'agent_build_sdk.sdk',
             'agent_build_sdk.sdk.role_agent', 'agent_build_sdk.sdk.agent',
             'agent_build_sdk.utils', 'agent_build_sdk.utils.logger'):
    mod(name)

role_mod = sys.modules['agent_build_sdk.model.roles']
role_mod.ROLE_WITCH = 'witch'
model_mod = sys.modules['agent_build_sdk.model.werewolf_model']
for status in ('START','VOTE_RESULT','SKILL','SKILL_RESULT','NIGHT_INFO',
               'DISCUSS','VOTE','RESULT','NIGHT'):
    setattr(model_mod, 'STATUS_' + status, status.lower())

class AgentReq:
    def __init__(self, status, name=None, message=None, round=None, role='witch'):
        self.status, self.name, self.message, self.round, self.role = status, name, message, round, role
class AgentResp:
    def __init__(self, success, result, errMsg=None):
        self.success, self.result, self.errMsg = success, result, errMsg
model_mod.AgentReq = AgentReq
model_mod.AgentResp = AgentResp
sys.modules['agent_build_sdk.utils.logger'].logger = logging.getLogger('mock.sdk')

class Memory:
    def __init__(self): self.var, self.history = {}, []
    def clear(self): self.var.clear(); self.history.clear()
    def has_variable(self, key): return key in self.var
    def set_variable(self, key, value): self.var[key] = value
    def load_variable(self, key): return self.var.get(key)
    def append_history(self, s): self.history.append(s)
    def load_history(self): return tuple(self.history)
class BasicRoleAgent:
    def __init__(self, role, model_name):
        self.memory = Memory()
        self.mock_response = ''
    def llm_caller(self, prompt): return self.mock_response
sys.modules['agent_build_sdk.sdk.role_agent'].BasicRoleAgent = BasicRoleAgent
sys.modules['agent_build_sdk.sdk.agent'].format_prompt = lambda prompt, data: prompt.format(**data)

from witch.witch_agent import WitchAgent, _direct_speech_signals


def start(seat='5号'):
    agent = WitchAgent('fake')
    agent.perceive(AgentReq('start', name=seat, round=1))
    return agent

def speak(agent, message, rnd=2):
    agent.mock_response = message
    return agent.interact(AgentReq('discuss', round=rnd)).result

def hear(agent, seat, message, rnd=2):
    agent.perceive(AgentReq('discuss', name=seat, message=message, round=rnd))

def vote(agent, choices='3号,4号,5号,6号', rnd=2):
    return agent.interact(AgentReq('vote', message=choices, round=rnd)).result

scenario = os.environ['WITCH_SCENARIO']
if scenario == 'room_370922_exact':
    w = start()
    speak(w, '4号今天突然转火踩我，逻辑非常牵强。昨天你投2号，理由是“谨慎观望”，现在2号被狼刀确认是真预，你却立刻改口说1号保我是狼队配合？这明显是见风使舵、强行找补的狼人视角。如果我是狼，昨晚根本不会跟票出1号，更不会让真预言家存活一晚。\n\n3号分析得对，4号昨天的票型确实难看，今天的解释更是漏洞百出，试图通过攻击好人来转移焦点。目前场上只剩我们四人，若再分票或误出好人，狼队直接获胜。我强烈建议今天全票出4号，他是目前唯一无法合理解释自己行为且')
    assert w._speech_plans[2]['target'] == '4号', w._speech_plans
    assert vote(w) == '4号'
elif scenario == 'public_same_round':
    w = start()
    hear(w, '6号', '我倾向今天出4号，不能分票')
    assert w._public_pushes == [(2, '6号', '4号')], w._public_pushes
    assert vote(w) == '4号'
elif scenario == 'suspicions_370680':
    w = start('2号')
    speak(w, '我是2号，平民。连续三个平安夜确实罕见，若狼队未统一刀或女巫已用解药，信息量极低。目前存活1、3、5号。回顾票型：第1轮1、5投3，第2轮1、5与我同投6，且3号曾自投。这种高度一致的投票行为让1号和5号嫌疑极大，尤其是他们从未报出有效查验，却精准跟票淘汰疑似好人。3号虽划水但无明确查杀指向。鉴于场上无人跳预言家，我倾向于认为狼坑在1、5之中。建议本轮重点观察1、5的发言逻辑，若无硬查杀，需警惕被狼队借刀杀人。', 3)
    assert set(w._speech_plans[3]['suspects']) == {'1号','5号'}, w._speech_plans
    assert vote(w, '1号,3号,5号', 3) in ('1号','5号')
elif scenario == 'room_370680_day2_protection':
    w = start('2号')
    speak(w, '我是2号，平民。昨晚平安夜，结合4号遗言和6号发言，目前场上无人报查验，信息确实匮乏。但我注意到票型异常：1号和5号首日投3，而2、3、6投4导致4出局。若4是好人，那狼坑极可能在1、5或3中；若4是狼，则需警惕其死后甩锅给3、6。鉴于6号今日主动复盘并质疑票型逻辑，暂不视为铁狼。建议预言家尽快出来报验，否则在缺乏硬查杀的情况下，盲目出票风险极大。我倾向于先观察1、5的后续反应，看谁更急于带节奏。', 2)
    assert '6号' in w._speech_plans[2]['protected'], w._speech_plans
    assert vote(w, '1号,3号,5号,6号', 2) != '6号'
elif scenario == 'valid_stronger_evidence_override':
    w = start()
    speak(w, '我今天决定投6号。')
    hear(w, '3号', '我是3号，真预言家。昨晚查验4号，结果是狼人')
    assert w._seer_claims['3号']['checks'] == [('4号','狼人')], w._seer_claims
    assert vote(w) == '4号'
elif scenario == 'source_of_claim_not_proof':
    w = start()
    hear(w, '3号', '3号说：我是预言家，昨晚查验4号是狼人')
    assert not w._seer_claims
elif scenario == 'the_real_seer_370922':
    w = start()
    hear(w, '2号', '我是2号，真预言家。昨晚我查验1号，结果是狼人。今天必须优先出1号。', 1)
    assert w._seer_claims['2号']['checks'] == [('1号','狼人')], w._seer_claims
    assert vote(w, '1号,2号,3号,4号,5号,6号', 1) == '1号'
elif scenario == 'negative_conditional_quotes':
    for s in ('我不建议今天投4号', '如果明天还有问题，我会投4号',
              '3号说：“我今天投4号”', '“我今天投4号”是别人说的',
              '我们先听4号，不要直接出4号', '昨天我投4号，今天再观察'):
        assert _direct_speech_signals(s)[0] is None, (s,_direct_speech_signals(s))
elif scenario == 'no_vote_from_mention':
    for s in ('目前2号、4号都值得听一听。', '先听4号陈述，不要急着下结论。',
              '昨天4号投3号，今天大家注意票型。'):
        assert _direct_speech_signals(s)[0] is None, (s,_direct_speech_signals(s))
elif scenario == 'legacy_public_push_not_leaked':
    w = start()
    hear(w, '6号', '我建议今天先出4号')
    assert w._public_pushes and w._public_pushes[0][-1] == '4号', w._public_pushes
    hear(w, '3号', '6号说我建议今天出4号')
    assert len(w._public_pushes) == 1, w._public_pushes
    hear(w, '4号', '如果5号是狼我会投5号')
    assert len(w._public_pushes) == 1, w._public_pushes
elif scenario == 'no_cross_round_leak':
    w = start()
    speak(w, '我今天投4号', 2)
    assert vote(w) == '4号'
    assert w._speech_plans[2]['target'] == '4号'
    # No day-2 goal may leak to day-3 voting.
    assert w._score_targets(['3号','4号','6号'], 3, 'vote')[0] == {'3号': 0., '4号': 0., '6号': 0.}
elif scenario == 'no_poison_just_from_speech':
    w = start()
    speak(w, '我今天投4号', 2)
    assert w._score_targets(['4号'],2,'poison')[0]['4号'] == 0.0
elif scenario == 'invalid_out_target':
    w = start()
    speak(w, '我今天投4号',2)
    assert vote(w,'3号,5号,6号') in ('3号','6号')
    w.perceive(AgentReq('vote_result', message='4号被投票出局', round=2))
    assert vote(w,'3号,4号,5号,6号',3) in ('3号','6号')
elif scenario == 'retry_and_reset':
    w = start()
    speak(w, '我今天投4号')
    a = vote(w)
    assert a == vote(w)
    w.perceive(AgentReq('start',name='5号',round=1))
    assert not w._speech_plans and not w._vote_decisions
elif scenario == 'counterclaim_witch_over_speech':
    w = start()
    speak(w, '我今天投3号')
    hear(w, '4号', '我是4号，真女巫，昨晚用过解药')
    assert vote(w) == '4号'
elif scenario == 'mild_suspicions_cannot_override_check':
    w = start()
    hear(w, '3号', '我是3号，真预言家，验4号，结果是好人')
    speak(w, '我怀疑4号，但也只是观察')
    scores,_,_ = w._score_targets(['4号','6号'],2,'vote')
    assert scores['4号'] < scores['6号'], scores
elif scenario == 'self_speech_not_public_influence':
    w = start()
    hear(w, '5号', '我今天投4号')
    assert not w._public_pushes
    assert w._speech_plans == {}
else:
    raise AssertionError('unknown scenario: ' + scenario)
print('SUCCESS-WITCH-SCENARIO:', scenario)
'''


class TestWitchVoteConsistency(unittest.TestCase):
    def _case(self, scenario):
        env = dict(os.environ, WITCH_SCENARIO=scenario,
                   PYTHONPATH=str(ROOT / 'werewolf'))
        r = subprocess.run([sys.executable, '-c', SCRIPT], cwd=str(ROOT / 'werewolf'),
                           env=env, capture_output=True, text=True, timeout=10)
        self.assertEqual(r.returncode, 0, scenario + '\n' + r.stdout + '\n' + r.stderr)
        self.assertIn('SUCCESS-WITCH-SCENARIO', r.stdout)

    def test_room_370922_exact(self): self._case('room_370922_exact')
    def test_public_same_round(self): self._case('public_same_round')
    def test_suspicions_370680(self): self._case('suspicions_370680')
    def test_room_370680_day2_protection(self): self._case('room_370680_day2_protection')
    def test_valid_stronger_evidence_override(self): self._case('valid_stronger_evidence_override')
    def test_source_of_claim_not_proof(self): self._case('source_of_claim_not_proof')
    def test_the_real_seer_370922(self): self._case('the_real_seer_370922')
    def test_negative_conditional_quotes(self): self._case('negative_conditional_quotes')
    def test_no_vote_from_mention(self): self._case('no_vote_from_mention')
    def test_legacy_public_push_not_leaked(self): self._case('legacy_public_push_not_leaked')
    def test_no_cross_round_leak(self): self._case('no_cross_round_leak')
    def test_no_poison_just_from_speech(self): self._case('no_poison_just_from_speech')
    def test_invalid_out_target(self): self._case('invalid_out_target')
    def test_retry_and_reset(self): self._case('retry_and_reset')
    def test_counterclaim_witch_over_speech(self): self._case('counterclaim_witch_over_speech')
    def test_mild_suspicions_cannot_override_check(self): self._case('mild_suspicions_cannot_override_check')
    def test_self_speech_not_public_influence(self): self._case('self_speech_not_public_influence')


if __name__ == '__main__':
    unittest.main()
