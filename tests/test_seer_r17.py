"""R17 leadership acceptance through actual SDK/ASGI and final action guard.
Every scenario rotates all six seats; no real model calls or referee labels.
"""
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = r'''
import os,sys,secrets
from fastapi.testclient import TestClient
from public_evidence import _extract_seer_claims
from vote_utils import public_vote_intent
import app
case=sys.argv[1]
obj=app.agent.role_agent_map['seer']; calls=[]; raw=None; prefer=None
obj.llm_caller=lambda prompt: calls.append(prompt) or raw
app._install_llm_probe(obj,'seer')
secrets.choice=lambda seq: prefer if prefer in seq else seq[0]
with TestClient(app.app) as client:
    def send(route,status=None,name=None,text=None,day=1,ok=True):
        r=client.post('/agent/'+route,json=dict(role='seer',status=status,round=day,name=name,message=text))
        assert r.status_code==200,r.text
        data=r.json();assert data['success']==ok,(route,status,text,data)
        return data.get('result')
    def notice(status,name=None,text=None,day=1):return send('perceive',status,name,text,day)
    def act(status='discuss',text=None,day=1,ok=True):return send('interact',status,me,text,day,ok)
    def say(s,t,day=1):notice('discuss',s,t,day)
    def reset(lead='on',gold=True):
        global raw,prefer
        raw=None;prefer=b;calls.clear();os.environ['SEER_R17_LEADERSHIP']=lead
        os.environ['SEER_SKILL_SELECTION_MODE']='fast';os.environ['SEER_FIRST_DAY_GOLD_MODE']='brief'
        send('init');notice('start',me);notice('night')
        if gold:
            assert act('skill',a)==a
            notice('skill_result',a,a+'是好人')
        notice('night_info',text='平安夜');notice('discuss')
    def dispute():
        say(b,f'我是预言家。昨晚查验{a}是狼人。今天建议投{a}。')
        say(a,f'我今天投{b}。');say(c,f'今天建议投{b}。')
    def gold_lead():
        say(b,f'{e}刚才说要投我。今天我先投{d}。')
        say(a,f'我今天投{b}。');say(c,f'今天建议投{b}。')
    def settled(missing=False,conflict=False,future=False,claim=False):
        if claim:say(b,f'我是预言家。昨晚查验{d}是好人。')
        # Both our vote and gold's vote are real; never use the intended vote as actual.
        for s,t in ((me,b),(a,c),(b,c),(c,b),(d,b),(e,c)):
            if missing and s==e:continue
            notice('vote',s,t)
        if conflict:notice('vote',e,b)
        notice('vote_result',text='平票，无人出局')
        if future:say(d,f'我是预言家。昨晚查验{b}是狼人。',3)
        notice('night',day=2)
    for shift in range(6):
        me,a,b,c,d,e=[f'{(i+shift)%6+1}号' for i in range(6)]
        choices=','.join((a,b,c,d,e))
        if case=='refute':
            reset();dispute();speech=act()
            assert b+'对'+a+'的报验与我的已确认查验相反' in speech,speech
            assert '独立' in speech and len(speech)<=210 and a+'是好人' in speech,speech
            assert public_vote_intent(speech,round_no=1)==b and act('vote',choices)==b and not calls
            claims=_extract_seer_claims(me,speech,1)
            assert {(q['target'],q['verdict']) for q in claims}=={(a,'好人')},claims
            fallback=obj.safe_timeout_speech(1)
            assert b+'对'+a+'的报验与我的已确认查验相反' in fallback and not calls,fallback
            reset('off');dispute();old=act();assert '查验相反' not in old and act('vote',choices)==b and not calls
        elif case=='refute_boundaries':
            for utterance in (f'{c}说：“我是预言家。昨晚查验{a}是狼人。”',f'假设我是预言家，昨晚查验{a}是狼人。',f'我是预言家。昨晚查验{a}是狼人。昨晚查验{a}是好人。'):
                reset();say(b,utterance);text=act();assert '我的已确认查验相反' not in text,text
            reset();dispute();say(b,'我撤回预言家身份。');text=act();assert '我的已确认查验相反' not in text,text
            reset();dispute();say(b,f'我是预言家。昨晚查验{d}是狼人。');text=act();assert '我的已确认查验相反' not in text,text
            reset();dispute();say(d,f'我是预言家。昨晚查验{e}是好人。');assert '我的已确认查验相反' not in act()
            reset();dispute();say(d,f'我是预言家。昨晚查验{a}是狼人。',2);assert '我的已确认查验相反' not in act()
            reset();dispute();assert '我的已确认查验相反' not in act(text='你已经出局，请发表最后的遗言')
        elif case=='gold':
            reset();gold_lead();speech=act();assert '前序发言未出现在我当时收到的记录中' in speech,speech
            assert a+'是好人' in speech and public_vote_intent(speech,round_no=1)==b,speech
            assert act('vote',choices)==b and not calls
            reset('off');gold_lead();old=act();assert public_vote_intent(old,round_no=1) is None,old
            assert act('vote',choices)==b and not calls
            reset();gold_lead();say(b,'刚才说错了，我撤回前面的话。');assert '前序发言未出现在我当时收到的记录中' not in act()
            reset();gold_lead();act();say(d,f'我是预言家。昨晚查验{e}是好人。');assert act('vote',choices)==d
        elif case=='unchanged_skill':
            # The rejected R17 information policy is not part of this version.
            # Compare both switch settings, including malformed input: do not
            # assert an invented R16 fallback for future/contradictory input.
            for variant in ('normal','missing','conflict','future','claim'):
                results=[]
                for lead in ('off','on'):
                    reset(lead);settled(**({variant:True} if variant!='normal' else {}))
                    first=act('skill',choices,2);assert first in choices.split(',') and first!=a
                    assert act('skill',choices,2)==first and not calls
                    results.append(first)
                assert results[0]==results[1],(variant,results)
            reset();settled();assert act('skill',choices,2)==b
            reset();notice('night',day=2);assert act('skill',choices,2)==b and not calls
        elif case=='hidden':
            reset(gold=False);raw=None;text=act();assert text and '我是预言家' not in text and not _extract_seer_claims(me,text,1),text
            assert len(calls)==1
            reset(gold=False);raw='我是预言家，昨晚查验'+a+'是好人。';text=act();assert '我是预言家' not in text and not _extract_seer_claims(me,text,1),text
            assert len(calls)==1
        else:raise AssertionError(case)
print('R17 PASS',case)
'''

class TestSeerR17(unittest.TestCase):
    def check_case(self,case):
        env=dict(os.environ,PYTHONPATH=str(ROOT/'werewolf'),MODEL_NAME='offline-r17',API_KEY='offline-test',BASE_URL='http://127.0.0.1:1',WEREWOLF_IFLOW_TRANSPORT_MODE='off',WEREWOLF_CORE_SHADOW='off',WEREWOLF_BAYES_MODE='off',WEREWOLF_CSP_MODE='off',DIAG_STATIC_ACTIONS='0',GOOD_TEAM_COORDINATION='on',SEER_R17_LEADERSHIP='on')
        p=subprocess.run([sys.executable,'-c',SCRIPT,case],env=env,cwd=ROOT,capture_output=True,encoding='utf-8',timeout=100)
        self.assertEqual(p.returncode,0,p.stdout+p.stderr)
        self.assertIn('R17 PASS '+case,p.stdout)
    def test_refutation_and_vote(self):self.check_case('refute')
    def test_refutation_boundaries(self):self.check_case('refute_boundaries')
    def test_gold_lead_and_new_evidence(self):self.check_case('gold')
    def test_unchanged_skill_and_reset(self):self.check_case('unchanged_skill')
    def test_no_reply_and_hidden_role(self):self.check_case('hidden')
