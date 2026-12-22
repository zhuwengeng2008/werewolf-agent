"""Public wolf speech must not copy private night plans (actual SDK, fake model)."""
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
ONLINE_LEAK = '昨晚平安夜，信息量确实有限。作为普通村民，我倾向于认为女巫可能使用了解药，或者狼人空刀试探。目前场上没有明显的查杀或强逻辑链，大家发言都比较谨慎。\n\n既然没有确凿的“狼坑”证据，我不建议盲目跟票，以免误伤好人导致轮次落后。我想听听是否有玩家跳预言家报查验？如果没有，我们可以先观察谁在刻意带节奏或回避关键问题。对于3号被提议击杀的情况，虽然他是目标，但仅凭此点不足以定罪，毕竟狼队也可能故意制造假象。建议大家理性分析，不要急于出牌，保留好人的容错空间。'
SCRIPT = r'''
import sys
from fastapi.testclient import TestClient
import app
from wolf.wolf_agent import _NEUTRAL_SPEECH
role = app.agent.role_agent_map['wolf']
reply = ''
prompts = []
def local_model(prompt):
    prompts.append(prompt)
    return reply
role.llm_caller = local_model
app._install_llm_probe(role, 'wolf')
with TestClient(app.app) as client:
    def post(route, **fields):
        r = client.post('/agent/'+route,json=dict(role='wolf', **fields))
        assert r.status_code == 200, r.text
        d = r.json()
        assert d['success'], d
        return d.get('result')
    def notice(status, name=None, message=None, day=1):
        post('perceive', status=status, name=name, message=message, round=day)
    def act(status, message=None, day=1):
        return post('interact', status=status, name=me, message=message, round=day)
    def reset(me_, mate_, target_):
        global me
        me = me_
        assert client.post('/agent/init').json()['success']
        notice('start', me, '你的队友是'+mate_)
        notice('night')
        notice('wolf_speech', mate_, '建议今晚击杀'+target_+'。私聊测试标记NIGHTPLAN_CANARY')
        notice('skill_result', message='夜间回执标记RECEIPT_CANARY')
        notice('night_info', message='平安夜')
        notice('discuss', target_, '公开发言标记PUBLIC_CANARY，我没有查验。')
    case = sys.argv[1]
    if case == 'output':
        reset('2号','6号','3号')
        reply = sys.argv[2]
        assert act('discuss') == _NEUTRAL_SPEECH, 'online speech not blocked'
        for i in range(1,7):
            me_ = f'{i}号'; mate_ = f'{i%6+1}号'; target = f'{(i+1)%6+1}号'
            for raw in [f'对于{target}被提议击杀的情况，暂时不定罪。',
                        f'昨晚商量刀{target}，说明信息很多。',
                        f'昨晚计划击杀{target}。',
                        f'{target[0]}号被建议袭击。',
                        f'关于{target[0]}号被提议击杀的消息。'.translate(str.maketrans('123456','１２３４５６')),
                        f'关于{target[0]}被建议刀的消息。',
                        f'第1夜的拟刀目标是{target}。']:
                reset(me_,mate_,target)
                reply = raw
                before = len(prompts)
                assert act('discuss') == _NEUTRAL_SPEECH, raw
                assert len(prompts) == before+1
                assert act('discuss') == _NEUTRAL_SPEECH
                assert len(prompts) == before+1
        reset('2号','6号','3号')
        reply = sys.argv[2]
        assert act('discuss') == _NEUTRAL_SPEECH, 'online speech not blocked'
        reset('2号','6号','3号')
        reply = '昨晚平安夜，可能是女巫使用了解药。3号的发言缺乏依据，我今天倾向投3号。'
        assert act('discuss') == reply
        reset('2号','6号','3号')
        reply = '1号公开自称女巫，说昨晚救了3号。这个说法还需要核对。'
        assert act('discuss') == reply
    elif case == 'context':
        reset('2号','6号','3号')
        reply = '我会继续核对公开票型。'
        assert act('discuss') == reply
        assert 'PUBLIC_CANARY' in prompts[-1]
        assert 'NIGHTPLAN_CANARY' not in prompts[-1], 'night dialogue leaked into public prompt'
        assert 'RECEIPT_CANARY' not in prompts[-1], 'skill receipt leaked into public prompt'
        reply = '1号'
        assert act('vote', '1号,3号,4号,5号') == '1号'
        assert 'NIGHTPLAN_CANARY' in prompts[-1] and 'RECEIPT_CANARY' in prompts[-1]
        assert act('wolf_speech', '1号,3号,4号,5号') == '今晚刀3号。'
        assert act('skill', '1号,3号,4号,5号') == '3号'
        reset('3号','5号','4号')
        reply = '我会继续核对公开票型。'
        assert act('discuss') == reply
        assert 'NIGHTPLAN_CANARY' not in prompts[-1] and 'RECEIPT_CANARY' not in prompts[-1]
    else: raise AssertionError(case)
print('WOLF_PRIVACY_PASS',case)
'''

class TestWolfPublicPrivacy(unittest.TestCase):
    def run_case(self, case, mode):
        env = dict(os.environ, PYTHONPATH=str(ROOT/'werewolf'), MODEL_NAME='offline-wolf-privacy',
                   API_KEY='offline-test',BASE_URL='http://127.0.0.1:1',DIAG_STATIC_ACTIONS='0',
                   WEREWOLF_IFLOW_TRANSPORT_MODE='off',WEREWOLF_SHARED_INTEL='1',
                   WEREWOLF_BAYES_MODE='off',WEREWOLF_CSP_MODE='off',
                   WEREWOLF_CORE_SHADOW=mode,WEREWOLF_CORE_SHADOW_VALUE='1')
        run = subprocess.run([sys.executable,'-c',SCRIPT,case,ONLINE_LEAK], env=env,cwd=ROOT,
                             capture_output=True,encoding='utf-8',timeout=60)
        self.assertEqual(run.returncode,0,run.stdout+run.stderr)
        self.assertIn('WOLF_PRIVACY_PASS',run.stdout)
    def test_output_off(self): self.run_case('output','off')
    def test_output_shadow(self): self.run_case('output','shadow')
    def test_context_off(self): self.run_case('context','off')
    def test_context_shadow(self): self.run_case('context','shadow')
