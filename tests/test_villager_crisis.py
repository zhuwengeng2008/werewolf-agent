"""Referee-grounded crisis tests using actual SDK/ASGI in isolated interpreters."""
import os
from pathlib import Path
import subprocess
import sys
import unittest
ROOT=Path(__file__).resolve().parents[1]
SCRIPT=r'''
import os,sys
from fastapi.testclient import TestClient
from vote_utils import public_vote_intent
import app
from villager.crisis import final_day_choice,ballot_leverage
obj=app.agent.role_agent_map['villager'];calls=[];raw=None
obj.llm_caller=lambda prompt:calls.append(prompt) or raw
app._install_llm_probe(obj,'villager')
with TestClient(app.app) as c:
 def send(route,status,name=None,text=None,day=1):
    r=c.post('/agent/'+route,json=dict(role='villager',status=status,round=day,name=name,message=text))
    assert r.status_code==200 and r.json()['success'],r.text
    return r.json().get('result')
 def notice(status,name=None,text=None,day=1):return send('perceive',status,name,text,day)
 def reset(me):
    calls.clear();assert c.post('/agent/init').json()['success'];notice('start',me)
 def say(s,t,day=1):notice('discuss',s,t,day)
 def action(status='discuss',choices=None,day=2):return send('interact',status,me,choices,day)
 for shift in range(6):
    me,a,b,d,e,f=[f'{(n+shift)%6+1}号' for n in range(6)]
    case=sys.argv[1];reset(me)
    if case=='history':
        notice('night_info',text='平安夜');say(a,f'我是预言家。昨晚查验{b}是狼人。');say(d,f'我是预言家。昨晚查验{b}是好人。')
        for voter,t in zip((me,a,b,d,e,f),(b,b,a,a,a,b)):notice('vote',voter,t)
        notice('vote_result',text='平票，无人出局');notice('night_info',text=f'昨晚{d}出局了',day=2)
        say(e,'今天先核对原话。',2);raw='没有报验，今天投'+b+'。'
        text=action();assert not calls,text
        assert all(t in text for t in (a,b,d,'好人','狼人','各3票','未证实','已出局')),text
        assert public_vote_intent(text,round_no=2) is None,text
        assert len(text)<=210 and obj.safe_timeout_speech(2)==text
        raw=f;assert action('vote',','.join((me,a,b,e,f)))==f
    elif case=='pressure':
        notice('night_info',text=f'昨晚{d}、{e}出局');notice('vote_result',f,f'{f}被投票出局');notice('night_info',text='平安夜',day=2)
        say(a,f'我今天投{me}。',2);say(b,f'今天建议集中票{me}。',2);raw=f'今天投{a}。'
        text=action();assert text==raw and len(calls)==1,text
        assert '单靠我一票不能避免我出局' in calls[-1],calls[-1]
        raw=None;calls.clear();text=action();assert len(calls)==1 and '单靠自己一票无法自救' in text and '三人局' in text,text
        assert a in text and b in text and public_vote_intent(text,round_no=2) is None,text
        assert obj.safe_timeout_speech(2)==text
        say(b,'我撤回之前的主票。',2)
        _,ev,_=obj._state(2,[a,b]);assert ev['crisis'].intents==((a,me),),ev
    elif case=='boundaries':
        notice('night_info',text=f'昨晚{d}出局',day=2);say(a,f'我今天投{me}。',2);say(b,f'我今天投{me}。',2)
        assert obj._state(2,[a,b,e,f])[1]['crisis'] is None
        notice('night_info',text='平安夜');notice('vote_result',text='平票，无人出局')
        assert obj._state(2,[a,b,e,f])[1]['crisis'] is not None
        assert obj._state(2,[a,b,e])[1]['crisis'] is None
        notice('night_info',text='平安夜',day=2)
        assert obj._state(2,[a,b,e,f])[1]['crisis'] is None
        reset(me);assert obj._state(2,[a,b,e,f])[1]['crisis'] is None
        notice('night_info',text=f'昨晚{d}出局');notice('vote_result',text='平票，无人出局');notice('night_info',text='平安夜',day=2)
        notice('vote',a,b,2)
        assert obj._state(2,[a,b,e,f])[1]['crisis'].prior_ballots==()
        notice('result',text='狼人阵营获胜',day=2);assert obj._state(2,[a,b,e,f])[1]['crisis'] is None
    elif case=='terminal':
        notice('night_info',text=f'昨晚{d}出局');notice('vote_result',e,f'{e}出局');notice('night_info',text=f'昨晚{f}出局',day=2);notice('vote_result',text='平票',day=2)
        notice('night_info',text='平安夜',day=3);notice('vote_result',text='平票',day=3);notice('night_info',text='平安夜',day=4)
        say(a,f'我今天投{b}。',4);say(b,f'我今天投{me}。',4)
        _,ev,pushes=obj._state(4,[a,b]);s=ev['crisis']
        assert ballot_leverage(s)[0]==(b,),s
        assert final_day_choice(s,a,[],[],[])[0]==b
        assert final_day_choice(s,b,[],[],[]) is None
        assert obj._decide_vote(a,[a,b],ev,pushes,me,a)[0]==a
        assert obj._decide_vote(None,[a,b],ev,pushes,me,a)[0]==b
        os.environ['VILLAGER_TERMINAL_VOTE']='off'
        assert obj._decide_vote(None,[a,b],ev,pushes,me,a)[0]==a
        os.environ['VILLAGER_TERMINAL_VOTE']='on'
        say(a,'我撤回主票。',4);say(b,'我暂不投任何人。',4)
        assert final_day_choice(obj._state(4,[a,b])[1]['crisis'],a,[],[],[]) is None
    else:raise AssertionError(case)
print('CRISIS PASS',case)
'''
class TestVillagerCrisis(unittest.TestCase):
    def check_case(self,case):
        env=dict(os.environ,PYTHONPATH=str(ROOT/'werewolf'),MODEL_NAME='offline-crisis',API_KEY='offline-test',BASE_URL='http://127.0.0.1:1',WEREWOLF_IFLOW_TRANSPORT_MODE='off',WEREWOLF_CORE_SHADOW='off',WEREWOLF_SHARED_INTEL='1',WEREWOLF_CSP_MODE='on',WEREWOLF_BAYES_MODE='on',DIAG_STATIC_ACTIONS='0',VILLAGER_CRISIS_DISCIPLINE='on',VILLAGER_TERMINAL_VOTE='on')
        p=subprocess.run([sys.executable,'-c',SCRIPT,case],env=env,cwd=ROOT,capture_output=True,encoding='utf-8',timeout=90)
        self.assertEqual(p.returncode,0,p.stdout+p.stderr)
        self.assertIn('CRISIS PASS '+case,p.stdout)
    def test_historical_claim_continuity(self):self.check_case('history')
    def test_pressure_and_withdrawal(self):self.check_case('pressure')
    def test_incomplete_census_and_reset(self):self.check_case('boundaries')
    def test_terminal_choice_and_switch(self):self.check_case('terminal')
