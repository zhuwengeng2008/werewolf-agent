"""First-two-day seer comparisons: real SDK/ASGI, no external model."""
import os
from pathlib import Path
import subprocess
import sys
import unittest
ROOT = Path(__file__).resolve().parents[1]

SCRIPT = r'''
import sys
from fastapi.testclient import TestClient
import app
from vote_utils import public_vote_intent
r=app.agent.role_agent_map['villager']; calls=[]; raw=None
r.llm_caller=lambda p: calls.append(p) or raw
app._install_llm_probe(r,'villager')
with TestClient(app.app) as c:
 def send(route,status=None,name=None,text=None,day=1):
    res=c.post('/agent/'+route,json=dict(role='villager',status=status,name=name,message=text,round=day)); assert res.status_code==200 and res.json()['success'],res.text
    return res.json().get('result')
 def reset(me):
    calls.clear();send('init');send('perceive','start',me);send('perceive','night_info',text='平安夜')
 def say(s,t,day=1):return send('perceive','discuss',s,t,day)
 def speech():return send('interact','discuss',me)
 def vote():return send('interact','vote',me,','.join(choices))
 for shift in range(6):
    me,a,b,t,x,y=[f'{(i+shift)%6+1}号' for i in range(6)];choices=[a,b,t,x,y];reset(me)
    def duel(target):
        say(a,f'我是预言家。昨晚查验{target}是狼人。今天投{target}。')
        say(b,f'我是预言家。昨晚查验{target}是好人。今天投{a}。')
    case=sys.argv[1]
    if case=='comparison':
        duel(t); raw=None; text=speech()
        assert f'{a}报验{t}为狼人' in text and f'{b}报验{t}为好人' in text,text
        assert '未证实' in text and '请' in text and len(text)<=210,text
        assert public_vote_intent(text) is None,text
        assert len(calls)==1 and '两条相反的报验' in calls[-1],calls
        raw=f'我今天投{x}。';calls.clear();assert speech()==raw and len(calls)==1
        assert r._decide_vote(x,choices,r._state(1,choices)[1],r._state(1,choices)[2],me)[0]==x
    elif case=='self':
        duel(me); raw=None; text=speech()
        assert f'{a}报验{me}为狼人' in text and f'{b}报验{me}为好人' in text,text
        assert '真实身份' in text and '不证明' in text and f'倾向投{a}' in text and not calls,text
        assert public_vote_intent(text) is None,text
        assert vote()==a and len(calls)==1
        reset(me);duel(me);raw=x;assert vote()==x
        reset(me);duel(me);say(b,'我撤回主票。');assert r._state(1,choices)[1]['duel_self_target'] is None
        reset(me);duel(me);r.remember_speech_plan(1,f'我今天投{x}。',r.game_epoch);raw=None;assert vote()==x
    elif case=='boundaries':
        for bad,day in [(f'{b}说“我是预言家，昨晚查验{me}是好人。”',1),(f'我是预言家。昨晚查验{me}是好人。',2),(f'我是预言家。昨晚验{me}，回执为空，我觉得他是好人。',1)]:
            reset(me);say(a,f'我是预言家。昨晚验{me}是狼人。');say(b,bad,day)
            assert r._state(1,choices)[1].get('report_duel') is None,bad
        reset(me);duel(me);say(b,'我撤回预言家身份。');assert r._state(1,choices)[1].get('report_duel') is None
        reset(me);duel(me);say(x,'我是预言家。');assert r._state(1,choices)[1].get('report_duel') is None
        reset(me);duel(me);say(b,f'昨晚查验{t}是好人。');assert r._state(1,choices)[1].get('report_duel') is None
        reset(me);duel(me);send('perceive','night_info',text=f'昨晚{a}出局',day=2);assert r._state(2,[b,t,x,y])[1].get('report_duel') is None
        reset(me);duel(me);os=__import__('os');os.environ['VILLAGER_REPORT_DUEL']='off';assert r._state(1,choices)[1].get('report_duel') is None;os.environ['VILLAGER_REPORT_DUEL']='on'
        reset(me);assert r._state(1,choices)[1].get('report_duel') is None
print('DUEL PASS',case)
'''

class TestDayOneDuel(unittest.TestCase):
    def test_report_not_suspicion(self):
        sys.path.insert(0,str(ROOT/'werewolf'))
        from public_evidence import _extract_seer_claims
        for shift in range(6):
            a,b=[f'{(i+shift)%6+1}号' for i in range(2)]
            for tail in ('回执为空，我怀疑他是狼人','没查出身份，他是狼人','我觉得他是狼人','我认为他是好人','我倾向他是狼','暂时没有结果，我觉得他是狼','结果是空值，我认为他是狼人'):
                self.assertEqual(_extract_seer_claims(a,f'我是预言家。昨晚验{b}，{tail}。',1),[],tail)
            for tail,expected in [('他是好人','好人'),('结果是狼人，我认为他需要回应','狼人'),('结果是好人，我怀疑其他人','好人'),('我验出的结果是好人','好人')]:
                rows=_extract_seer_claims(a,f'我是预言家。昨晚验{b}，{tail}。',1)
                self.assertEqual([(x['target'],x['verdict']) for x in rows],[(b,expected)],tail)
    def run_case(self,case):
        env=dict(os.environ,PYTHONPATH=str(ROOT/'werewolf'),MODEL_NAME='offline-duel',API_KEY='offline-test',BASE_URL='http://127.0.0.1:1',WEREWOLF_IFLOW_TRANSPORT_MODE='off',WEREWOLF_SHARED_INTEL='1',WEREWOLF_CSP_MODE='on',WEREWOLF_BAYES_MODE='on',WEREWOLF_CORE_SHADOW='off',DIAG_STATIC_ACTIONS='0',VILLAGER_REPORT_DUEL='on',VILLAGER_CRISIS_DISCIPLINE='on',VILLAGER_TERMINAL_VOTE='off')
        p=subprocess.run([sys.executable,'-c',SCRIPT,case],cwd=ROOT,env=env,capture_output=True,encoding='utf-8',timeout=90)
        self.assertEqual(p.returncode,0,p.stdout+p.stderr)
        self.assertIn('DUEL PASS '+case,p.stdout)
    def test_comparison(self):self.run_case('comparison')
    def test_self_refutation(self):self.run_case('self')
    def test_boundaries(self):self.run_case('boundaries')
