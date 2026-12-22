"""Replay-shaped late counterclaim tests: only public evidence and own role."""
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
SCRIPT=r'''
import sys
from fastapi.testclient import TestClient
import app
role='villager'
with TestClient(app.app) as client:
    def post(route,status=None,name=None,message=None,day=1):
        res=client.post('/agent/'+route,json=dict(role=role,status=status,name=name,message=message,round=day))
        assert res.status_code==200 and res.json()['success'],res.text
        return res.json().get('result')
    def notice(who, text, day=1):
        return post('perceive','discuss',who,text,day)
    for shift in range(6):
        # Only abstract visible roles: first claimant, self, second claimant,
        # supporting speaker, accused non-claimant, another speaker.
        a,me,b,c,x,y=[f'{(n+shift)%6+1}号' for n in range(6)]
        choices=[a,b,c,x,y]
        def setup():
            post('init'); post('perceive','start',me)
            post('perceive','night_info',message='平安夜')
            notice(y,f'综合当前公开声明和已结算票型，我今天投{x}，请核对依据。')
            notice(a,f'我是预言家，查验{x}是狼人。今天建议集中票{x}。')
            text=post('interact','discuss',me)
            notice(me,text)
            r=app.agent.role_agent_map[role]
            assert r._speech_plan(1,choices)[0]==x,text
            return r
        r=setup()
        notice(b,f'我是预言家，查验{me}是好人。今天建议集中票{a}。')
        notice(c,f'第1天我倾向投{x}，请补充能核对的发言和票型。')
        notice(x,f'场上有预言家对跳，不能把任何自述当官方查验。综合矛盾报验与公开票向，我今天投{a}。')
        _,ev,pushes=r._state(1,choices)
        assert r._decide_vote(None,choices,ev,pushes,me,x)[0]==a,(shift,ev)
        # Revoking an old anchor must not automatically authenticate the late claimant.
        for candidate in choices:
            assert r._decide_vote(candidate,choices,ev,pushes,me,x)[0]==candidate,(shift,candidate,ev)
        r.llm_caller=lambda _:None
        assert post('interact','vote',me,','.join(choices))==a
        # A quotation, a future-round statement, a duplicate, or an explicitly
        # contradictory challenger cannot create this same-round signal.
        for text, day in [(f'我听到{b}说“我是预言家，查验{me}是好人。今天投{a}。”',1),
                          (f'我是预言家，查验{me}是好人。今天建议集中票{a}。',2),
                          (f'我是预言家，查验{me}是狼人。今天建议集中票{a}。',1)]:
            r=setup(); notice(b,text,day)
            _,ev,pushes=r._state(1,choices)
            assert not ev.get('stale_public_plan'),(shift,text,ev)
        r=setup()
        notice(b,f'我是预言家，查验{me}是好人。今天建议集中票{a}。')
        for non_retraction in ('我不撤回预言家身份。', '如果我撤回预言家身份。',
                               '我撤回预言家身份？', '有人说“我撤回预言家身份。”'):
            notice(b,non_retraction)
            assert r._state(1,choices)[1].get('stale_public_plan')==x
        notice(b,'我撤回预言家身份。')
        _,ev,pushes=r._state(1,choices)
        assert not ev.get('stale_public_plan'),ev
        # A role-only counterclaim can cancel the original sole-claim premise,
        # but lacks the specific reciprocal evidence to prefer the accuser.
        r=setup(); notice(b,'我是预言家。')
        _,ev,pushes=r._state(1,choices)
        assert ev.get('stale_public_plan')==x,ev
        assert not ev.get('contested_anchor_alternative'),ev
        # Without a changed premise, an unsupported model cannot switch plans.
        r=setup()
        _,ev,pushes=r._state(1,choices)
        assert not ev.get('stale_public_plan'),ev
        assert r._decide_vote(c,choices,ev,pushes,me,x)[0]==x
print('LATE-SEER-P1-PASS')
'''

class TestLateSeerPlanP1(unittest.TestCase):
    def run_mode(self,mode):
        env=dict(os.environ,PYTHONPATH=str(ROOT/'werewolf'),MODEL_NAME='offline-late-seer',API_KEY='offline-test',BASE_URL='http://127.0.0.1:1',WEREWOLF_IFLOW_TRANSPORT_MODE='off',WEREWOLF_CORE_SHADOW=mode,WEREWOLF_CORE_SHADOW_VALUE='1',WEREWOLF_BAYES_MODE='off',WEREWOLF_CSP_MODE='off',DIAG_STATIC_ACTIONS='0')
        run=subprocess.run([sys.executable,'-c',SCRIPT],env=env,cwd=ROOT,capture_output=True,encoding='utf-8',timeout=45)
        self.assertEqual(run.returncode,0,run.stdout+run.stderr)
        self.assertIn('LATE-SEER-P1-PASS',run.stdout)
    def test_off(self): self.run_mode('off')
    def test_shadow(self): self.run_mode('shadow')
