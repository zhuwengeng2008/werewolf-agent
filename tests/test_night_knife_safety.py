"""Night action safety against ambiguous model output and reordered callbacks."""
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = r'''
import os,sys
from fastapi.testclient import TestClient
from agent_build_sdk.model.werewolf_model import AgentReq
import app
obj=app.agent.role_agent_map['wolf']; calls=[]; raw=None
obj.llm_caller=lambda prompt:calls.append(prompt) or raw
app._install_llm_probe(obj,'wolf')
case=sys.argv[1]
with TestClient(app.app) as client:
    def send(route,status=None,name=None,text=None,day=1):
        res=client.post('/agent/'+route,json=dict(role='wolf',status=status,round=day,name=name,message=text))
        assert res.status_code==200 and res.json()['success'],res.text
        return res.json().get('result')
    def reset(mode='off'):
        global raw
        raw=None;calls.clear();os.environ['WOLF_TEAM_TACTICS']=mode
        send('init');send('perceive','start',me,'你的队友是'+mate);send('perceive','night')
    def act(status='skill',day=1):return send('interact',status,me,choices,day)
    for offset in range(6):
        me,mate,a,b,c,d=[f'{(i+offset)%6+1}号' for i in range(6)]
        choices=','.join((me,mate,a,b,c,d))
        if case=='ambiguous':
            for text in (f'如果今晚需要自刀，可以击杀{me}。',f'有人提出今晚刀{me}，但尚未决定。',f'假设今晚刀{me}是否可行？',f'今晚刀{me}？',f'今晚不要刀{me}。'):
                reset();raw=text
                assert act()==a,(text,calls)
                assert act()==a and len(calls)==1,(text,calls)
        elif case=='explicit':
            for text in (me,me[0],f'今晚刀{me}。',f'决定今晚击杀{me}。',f'【{me}】'):
                reset();raw=text;assert act()==me,text
                assert act()==me and len(calls)==1,text
            for text in (b,b[0],f'建议今晚刀{b}，他发言比较强势。'):
                reset();raw=text;assert act()==b,text
                assert act()==b and len(calls)==1,text
        elif case=='committed':
            for mode in ('off','adaptive'):
                reset(mode);raw=b;assert act()==b
                raw=c;assert act('wolf_speech').startswith(f'今晚刀{b}。')
                assert len(calls)==1 and act()==b
                assert act('wolf_speech').startswith(f'今晚刀{b}。') and len(calls)==1
                reset(mode);raw=c;assert act()==c
                assert act('wolf_speech').startswith(f'今晚刀{c}。') and len(calls)==1
        elif case=='prior_plan':
            for mode in ('off','adaptive'):
                reset(mode);send('perceive','wolf_speech',mate,f'今晚刀{b}。')
                raw=c;first=act('wolf_speech');assert first.startswith(f'今晚刀{b}。')
                assert act()==b and act('wolf_speech')==first and not calls
                reset(mode);raw=c;first=act('wolf_speech');assert first.startswith(f'今晚刀{c}。')
                raw=b;assert act()==c and act('wolf_speech')==first and len(calls)==1
        elif case=='fallback':
            reset();req=AgentReq(role='wolf',status='skill',round=1,name=me,message=choices)
            assert obj.safe_night_skill(req).result==a
            raw=b;assert act('wolf_speech').startswith(f'今晚刀{a}。')
            assert act()==a and not calls
            send('perceive','night_info',text='平安夜');send('perceive','night',day=2)
            raw=c;assert act(day=2)==c
            assert act('wolf_speech',2).startswith(f'今晚刀{c}。') and len(calls)==1
print('NIGHT SAFETY PASS',case)
'''

class TestNightKnifeSafety(unittest.TestCase):
    def check_case(self,case):
        env=dict(os.environ,PYTHONPATH=str(ROOT/'werewolf'),MODEL_NAME='offline-night-safety',API_KEY='offline-test',BASE_URL='http://127.0.0.1:1',WEREWOLF_IFLOW_TRANSPORT_MODE='off',WEREWOLF_CORE_SHADOW='off',WOLF_FAKE_SEER_MODE='off',WEREWOLF_BAYES_MODE='off',WEREWOLF_CSP_MODE='off',DIAG_STATIC_ACTIONS='0')
        p=subprocess.run([sys.executable,'-c',SCRIPT,case],env=env,cwd=ROOT,capture_output=True,encoding='utf-8',timeout=90)
        self.assertEqual(p.returncode,0,p.stdout+p.stderr)
        self.assertIn('NIGHT SAFETY PASS '+case,p.stdout)
    def test_ambiguous_selfknife(self):self.check_case('ambiguous')
    def test_explicit_selfknife_and_other_targets(self):self.check_case('explicit')
    def test_skill_before_private_speech(self):self.check_case('committed')
    def test_existing_private_plan(self):self.check_case('prior_plan')
    def test_deadline_fallback_and_new_night(self):self.check_case('fallback')
