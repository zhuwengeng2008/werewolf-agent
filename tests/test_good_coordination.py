"""Seat-local god coordination through actual SDK/ASGI; no real LLM calls."""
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
case=sys.argv[1]
role='seer' if case.startswith('seer') else 'witch'
obj=app.agent.role_agent_map[role]; calls=[]; raw=None
obj.llm_caller=lambda p: calls.append(p) or raw
app._install_llm_probe(obj,role)
with TestClient(app.app) as client:
 def send(route,status,name=None,text=None,day=1):
    r=client.post('/agent/'+route,json=dict(role=role,status=status,round=day,name=name,message=text))
    assert r.status_code==200,r.text
    data=r.json(); assert data['success'],data
    return data.get('result')
 def notice(status,name=None,text=None,day=1):return send('perceive',status,name,text,day)
 def say(s,t,day=1):return notice('discuss',s,t,day)
 def act(status='discuss',text=None,day=1):return send('interact',status,me,text,day)
 def reset(night='平安夜'):
    global raw
    raw=None;calls.clear();assert client.post('/agent/init').json()['success'];notice('start',me);notice('night')
    if night is not None:notice('night_info',text=night)
 def check(t,side,day):
    assert act('skill',t,day)==t
    notice('skill_result',t,t+'是'+side,day)
 def second():
    notice('vote_result',text='平票，无人出局');notice('night',day=2);notice('night_info',text='平安夜',day=2)
 for shift in range(6):
    me,a,b,c,d,e=[f'{(i+shift)%6+1}号' for i in range(6)]
    choices=','.join((a,b,c,d,e));reset()
    if case=='seer_two_wolves':
        check(a,'狼人',1);second();check(b,'狼人',2)
        say(c,f'我今天投{b}。',2);say(d,f'今天建议投{b}。',2);say(e,f'我今天投{a}。',2)
        text=act(day=2);assert public_vote_intent(text,round_no=2)==b,text
        assert '至少3票' in text and a+'是狼人' in text and b+'是狼人' in text,text
        assert act('vote',choices,2)==b and act('vote',choices,2)==b and not calls
    elif case=='seer_hard_anchor':
        check(a,'好人',1);second();check(b,'狼人',2)
        for s in (c,d,e):say(s,f'我今天投{a}。',2)
        text=act(day=2);assert public_vote_intent(text,round_no=2)==b,text
        assert act('vote',choices,2)==b and not calls
    elif case=='seer_equal':
        check(a,'好人',1)
        say(b,f'我是预言家。昨晚查验{e}是好人。');say(c,f'我是预言家。昨晚查验{d}是好人。')
        say(a,f'我今天投{c}。');say(d,f'今天建议投{c}。')
        text=act();assert public_vote_intent(text,round_no=1)==c,text
        assert act('vote',choices)==c and not calls
    elif case=='witch_refute':
        raw=f'我今天投{b}。';act()
        say(a,f'我是预言家。昨晚查验{me}是狼人。今天建议投{me}。')
        say(c,f'我是预言家。昨晚查验{b}是狼人。今天建议投{b}。')
        say(d,f'我今天投{a}。');say(e,f'今天建议投{a}。')
        assert act('vote',choices)==a
        # A fresh legal speaking opportunity gives the actual refutation.
        reset();say(a,f'我是预言家。昨晚查验{me}是狼人。今天建议投{me}。')
        say(c,f'我是预言家。昨晚查验{b}是狼人。今天建议投{b}。')
        say(d,f'我今天投{a}。');say(e,f'今天建议投{a}。')
        text=act();assert '真实阵营矛盾' in text and '至少3票' in text,text
        assert '我是女巫' not in text and public_vote_intent(text,round_no=1)==a,text
        assert text.count('至少3票')==1,text
        assert act('vote',choices)==a and len(calls)==1
    elif case=='witch_common':
        say(a,f'我是预言家。昨晚查验{c}是狼人。今天建议投{c}。')
        say(b,f'我是预言家。昨晚查验{c}是狼人。今天建议投{c}。')
        say(d,f'我今天投{c}。')
        text=act();assert '共同狼候选' in text and '可能都不可信' in text,text
        assert public_vote_intent(text,round_no=1)==c and act('vote',choices)==c,text
        reset();say(a,f'我是预言家。昨晚查验{c}是狼人。');say(b,f'我是预言家。昨晚查验{d}是好人。')
        text=act();assert a+'报验'+c in text and b+'报验'+d in text and '未经证实' in text,text
        assert public_vote_intent(text,round_no=1) is None,text
        say(b,'我撤回预言家身份。');say(b,f'我今天投{c}。');say(b,'我撤回主票。')
        council=obj._council.snapshot(1);assert council.active==(a,) and b not in dict(council.board.intents),council
    elif case=='witch_collusion':
        # Independent true role labels are intentionally NOT provided.
        # Two purported seers repeating the same black can be colluding.
        assert act('skill',f'今晚{a}被杀，解药可用，毒药可用')=='救'+a
        notice('skill_result',text='女巫救了'+a)
        say(a,f'我今天投{c}。');say(b,f'我今天投{c}。')
        raw=f'我今天投{c}。';act()
        say(d,f'我是预言家。昨晚查验{a}是狼人。今天建议投{a}。')
        say(c,f'我是预言家。昨晚查验{a}是狼人。今天建议投{a}。')
        say(e,f'我今天投{a}。')
        assert act('vote',choices)==c
    elif case=='witch_boundaries':
        reset(None);say(a,f'我是预言家。昨晚查验{me}是狼人。')
        assert obj._council.snapshot(1) is None
        notice('night_info',text='平安夜');say(b,f'我今天投{a}。')
        assert obj._council.snapshot(1,[a,b,c]) is None
        council=obj._council.snapshot(1);assert council.accounts[0].problems==('与本人确定身份冲突',),council
        notice('vote',c,a);assert c not in dict(obj._council.snapshot(1).board.intents)
        notice('night_info',text=f'昨晚{c}出局');assert obj._council.snapshot(1) is None
        reset();assert not obj._council.snapshot(1).accounts
        say(a,f'我是预言家。昨晚查验{b}是好人。昨晚查验{c}是狼人。')
        assert '报验对象超出已过夜数' in obj._council.snapshot(1).accounts[0].problems
        os.environ['GOOD_TEAM_COORDINATION']='off';assert obj._council.snapshot(1) is None
        os.environ['GOOD_TEAM_COORDINATION']='on';notice('result',text='狼人阵营获胜');assert obj._council.snapshot(1) is None
    else:raise AssertionError(case)
print('GOOD COORDINATION PASS',case)
'''

class TestGoodCoordination(unittest.TestCase):
    def run_case(self,case):
        env=dict(os.environ,PYTHONPATH=str(ROOT/'werewolf'),MODEL_NAME='offline-good-coordination',API_KEY='offline-test',BASE_URL='http://127.0.0.1:1',WEREWOLF_IFLOW_TRANSPORT_MODE='off',WEREWOLF_CORE_SHADOW='off',WEREWOLF_SHARED_INTEL='1',WEREWOLF_CSP_MODE='on',WEREWOLF_BAYES_MODE='on',DIAG_STATIC_ACTIONS='0',GOOD_TEAM_COORDINATION='on')
        result=subprocess.run([sys.executable,'-c',SCRIPT,case],env=env,cwd=ROOT,capture_output=True,encoding='utf-8',timeout=90)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
        self.assertIn('GOOD COORDINATION PASS '+case,result.stdout)
    def test_seer_two_confirmed_wolves(self):self.run_case('seer_two_wolves')
    def test_seer_verified_anchor(self):self.run_case('seer_hard_anchor')
    def test_seer_equal_evidence(self):self.run_case('seer_equal')
    def test_witch_refute_and_vote(self):self.run_case('witch_refute')
    def test_witch_conditional_common(self):self.run_case('witch_common')
    def test_witch_colluding_reports_preserve_supported_plan(self):self.run_case('witch_collusion')
    def test_witch_census_and_reset(self):self.run_case('witch_boundaries')
