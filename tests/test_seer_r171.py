"""R17.1 night-phase invariants via the real SDK and ASGI endpoint.
The test uses no network, real hidden roles, or future labels. Invalid-order
notifications are deliberately injected as adversarial inputs, not as facts.
"""
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = r'''
import os, sys, secrets, logging
from fastapi.testclient import TestClient
import app
from public_evidence import _extract_seer_claims
logging.disable(logging.CRITICAL)
case=sys.argv[1]
obj=app.agent.role_agent_map['seer']; calls=[]; reply=None; prefer=None
obj.llm_caller=lambda prompt: calls.append(prompt) or reply
app._install_llm_probe(obj,'seer')
secrets.choice=lambda seq: prefer if prefer in seq else seq[0]
with TestClient(app.app) as client:
    def send(route,status=None,name=None,text=None,day=1,ok=True):
        r=client.post('/agent/'+route,json=dict(role='seer',status=status,round=day,name=name,message=text))
        assert r.status_code==200,r.text
        data=r.json(); assert data['success']==ok,(route,status,text,data)
        return data.get('result')
    def notice(status,name=None,text=None,day=1): return send('perceive',status,name,text,day)
    def act(status='skill',text=None,day=1,ok=True): return send('interact',status,me,text,day,ok)
    def reset(mode='fast',gold=True):
        global reply,prefer
        calls.clear();reply=None;prefer=b
        os.environ['SEER_SKILL_SELECTION_MODE']='fast'
        send('init');notice('start',me);notice('night')
        if gold:
            assert act(text=a)==a
            notice('skill_result',a,a+'是好人')
        notice('night_info',text='平安夜')
        os.environ['SEER_SKILL_SELECTION_MODE']=mode
    def settle(day=1,text='平票，无人出局'):
        notice('vote_result',text=text,day=day)
    def claim(seat,day): notice('discuss',seat,'我是预言家。昨晚查验'+a+'是好人。',day)
    for shift in range(6):
        me,a,b,c,d,e=[f'{(i+shift)%6+1}号' for i in range(6)]
        choices=','.join((b,c,d,e,a))
        if case=='phase':
            for variant in ('future','same_day','future_ballot','same_day_ballot','future_attempt','future_receipt','unclosed','conflict_ballot','conflict_settlement','malformed_settlement','duplicate'):
                reset();settle();notice('night',day=2)
                if variant=='future':claim(c,3)
                elif variant=='same_day':claim(c,2)
                elif variant in ('future_ballot','same_day_ballot'):
                    day=3 if variant=='future_ballot' else 2
                    notice('vote',c,me,day);settle(day)
                elif variant in ('future_attempt','future_receipt'):
                    assert act(text=b,day=3)==b
                    if variant=='future_receipt':notice('skill_result',b,b+'是狼人',3)
                elif variant=='unclosed':
                    # Day 1 without settlement: reset to a fresh prefix.
                    reset();notice('vote',c,me);notice('night',day=2)
                elif variant=='conflict_ballot':notice('vote',c,me);notice('vote',c,d)
                elif variant=='conflict_settlement':
                    notice('vote',c,me);notice('vote_result',d,d+'被投票出局')
                elif variant=='malformed_settlement':
                    reset();notice('vote',c,me);settle(text='未收到结算');notice('night',day=2)
                elif variant=='duplicate':
                    notice('vote',c,a);notice('vote',c,a);notice('vote',b,a)
                first=act(text=choices,day=2)
                assert first==b,(shift,variant,first,b)
                assert act(text=','.join(reversed(choices.split(','))),day=2)==b
                assert not calls
        elif case=='legitimate':
            # Genuine earlier counterclaim, genuine settled ballot and retry.
            for variant in ('claim','ballot'):
                reset()
                if variant=='claim':claim(c,1)
                else:notice('vote',c,me)
                settle();notice('night',day=2)
                assert act(text=choices,day=2)==c
                notice('skill_result',c,c+'是狼人',2)
                assert act(text=choices,day=2)==c
                act(text=b,day=2,ok=False)
                assert obj.memory.load_variable('seer_verified_by_round')['2']==(c,'狼人')
            # Newer retraction must not be overwritten by a late old claim.
            reset();claim(c,1);settle();notice('night',day=2)
            notice('night_info',text='平安夜',day=2)
            notice('discuss',c,'我不是预言家，我退水。',2);settle(2)
            claim(c,1);notice('night',day=3)
            assert act(text=choices,day=3)==b
            # Identical duplicate after retraction in the same day.
            reset();claim(c,1);notice('discuss',c,'我不是预言家，我退水。');claim(c,1)
            settle();notice('night',day=2)
            assert act(text=choices,day=2)==b
            # New game and unknown round with no night event are isolated.
            send('init');notice('start',me);assert act(text=choices,day=None)==b
            assert not calls
        elif case=='llm':
            # Compare entire prompt, including shared/Bayes/CSP annotations,
            # across the same valid prefix with or without later data.
            results=[];prompts=[]
            for inject in (False,True):
                reset('llm');notice('discuss',c,'我是预言家。昨晚查验'+a+'是好人。');notice('vote',c,me);settle()
                if inject:
                    os.environ['SEER_SKILL_SELECTION_MODE']='fast'
                    assert act(text=b,day=3)==b
                    notice('skill_result',b,b+'是狼人',3)
                    notice('discuss',d,'FUTURE_PRIVATE_SENTINEL 我是预言家。',2)
                    notice('vote',d,me,2);settle(2)
                    # A same-night unsolicited receipt must not enter any summary.
                    notice('skill_result',a,a+'是狼人',2)
                    os.environ['SEER_SKILL_SELECTION_MODE']='llm'
                notice('night',day=2)
                reply=None
                result=act(text=choices,day=2)
                assert result==c and len(calls)==1,(result,calls)
                assert 'FUTURE_PRIVATE_SENTINEL' not in calls[0]
                results.append(result);prompts.append(calls[0])
                assert act(text=choices,day=2)==c and len(calls)==1
            assert results[0]==results[1] and prompts[0]==prompts[1],(shift,prompts)
            reset('llm');settle();notice('night',day=2);reply=d
            assert act(text=choices,day=2)==d and len(calls)==1
        else:raise AssertionError(case)
print('R171 PASS',case)
'''

class TestSeerR171(unittest.TestCase):
    def check(self, case):
        env=dict(os.environ,PYTHONPATH=str(ROOT/'werewolf'),MODEL_NAME='offline-r171',API_KEY='offline-test',BASE_URL='http://127.0.0.1:1',WEREWOLF_IFLOW_TRANSPORT_MODE='off',WEREWOLF_CORE_SHADOW='off',WEREWOLF_SHARED_INTEL='1',WEREWOLF_BAYES_MODE='on',WEREWOLF_CSP_MODE='on',DIAG_STATIC_ACTIONS='0',GOOD_TEAM_COORDINATION='on',SEER_R17_LEADERSHIP='on')
        p=subprocess.run([sys.executable,'-c',SCRIPT,case],cwd=ROOT,env=env,capture_output=True,encoding='utf-8',timeout=100)
        self.assertEqual(p.returncode,0,p.stdout+p.stderr)
        self.assertIn('R171 PASS '+case,p.stdout)
    def test_night_phase_cutoff_and_bad_ballots(self):self.check('phase')
    def test_valid_evidence_retry_and_reset(self):self.check('legitimate')
    def test_model_prompt_and_fallback_phase_cutoff(self):self.check('llm')
