"""Real SDK/ASGI wolf public tactics, no real LLM or network."""
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
SCRIPT=r'''
import os,sys,time
from fastapi.testclient import TestClient
from agent_build_sdk.model.werewolf_model import AgentReq
from public_evidence import _is_self_seer,_extract_seer_claims
from vote_utils import public_vote_intent
from wolf.wolf_agent import _unsafe_public_wolf_speech,_NEUTRAL_SPEECH
from wolf.tactics import Tactics,Table
import app
obj=app.agent.role_agent_map['wolf']; calls=[]; reply=None

def fake_model(prompt):
    calls.append(prompt)
    return reply
obj.llm_caller=fake_model
app._install_llm_probe(obj,'wolf')
case=sys.argv[1]
with TestClient(app.app) as client:
    def send(route,status,name=None,text=None,day=1,expect=True):
        res=client.post('/agent/'+route,json=dict(role='wolf',status=status,round=day,name=name,message=text))
        assert res.status_code==200,res.text
        data=res.json(); assert data['success']==expect,data
        return data.get('result')
    def notice(status,name=None,text=None,day=1): return send('perceive',status,name,text,day)
    def speak(s,text,day=1):return notice('discuss',s,text,day)
    def act(status='discuss',text=None,day=1,expect=True):return send('interact',status,me,text,day,expect)
    def reset(*,night='平安夜',mode='adaptive',known_mate=True):
        global reply
        reply=None;calls.clear();os.environ['WOLF_TEAM_TACTICS']=mode
        assert client.post('/agent/init').json()['success']
        notice('start',me,'你的队友是'+mate if known_mate else '');notice('night')
        notice('wolf_speech',mate,f'今晚刀{a}。PRIVATE_CANARY')
        notice('skill_result',text='RECEIPT_CANARY')
        if night is not None:notice('night_info',text=night)
    def assert_safe(text):
        assert text and len(text)<=230 and not _unsafe_public_wolf_speech(text),text
        assert 'PRIVATE_CANARY' not in text and 'RECEIPT_CANARY' not in text,text
    def first_bluff():
        speak(mate,f'我今天投{a}。');speak(b,f'我今天投{a}。')
        text=act();assert_safe(text)
        assert _is_self_seer(text,me) and public_vote_intent(text)==a,text
        assert len(_extract_seer_claims(me,text,1))==1,text
        assert obj._tactics.plans[1].kind=='bluff' and obj._tactics.checks==((1,a,'狼人'),),obj._tactics.plans
        return text
    for shift in range(6 if case!='deadline' else 1):
        me,mate,a,b,c,d=[f'{(i+shift)%6+1}号' for i in range(6)]
        choices=','.join((mate,a,b,c,d))
        if case=='bluff':
            reset();before=len(calls);private=act('wolf_speech',choices)
            assert private.startswith(f'今晚刀{a}。') and '避免双跳' in private,private
            assert act('wolf_speech',choices)==private and act('skill',choices)==a
            assert len(calls)==before
            text=first_bluff();assert not calls
            speak(c,'我会核对原话。');assert act()==text
            assert act('vote',choices)==a and not calls
            # An actual sent report, never a draft, determines the next day.
            planned=obj._tactics.next_check
            notice('vote_result',text='平票，无人出局');notice('night',day=2);notice('night_info',text='平安夜',day=2)
            speak(mate,f'我今天投{a}。',2);speak(b,f'我今天投{a}。',2)
            two=act(day=2);assert_safe(two)
            assert obj._tactics.checks==((1,a,'狼人'),(2,planned,'好人')),obj._tactics.checks
            checks=_extract_seer_claims(me,two,2);assert {(x['target'],x['verdict']) for x in checks}=={(a,'狼人'),(planned,'好人')},two
            assert act(day=2)==two and act('vote',choices,2)==a and not calls
            notice('vote_result',me,f'{me}被投票出局',2)
            last=act(text='你已经出局，请发表最后的遗言',day=2)
            assert _is_self_seer(last,me) and public_vote_intent(last,round_no=2) is None,last
            assert len(obj._tactics.checks)==2
            # If the promised target was already ejected, replacement is
            # selected from the pre-night living roster, not day-two guesses.
            reset();first_bluff();planned=obj._tactics.next_check
            notice('vote_result',planned,f'{planned}被投票出局');notice('night',day=2);notice('night_info',text='平安夜',day=2)
            two=act(day=2);assert '改验' in two and obj._tactics.checks[1][1]!=planned,two
            # Publicly promised gold cannot become a candidate-order fallback.
            gold=obj._tactics.checks[1][1]
            assert gold not in obj._tactics.story_choices([a,gold])
            remaining=[s for s in (mate,a,b,c,d) if s!=planned]
            # Even a model or HTTP fallback selecting the previously reported
            # gold cannot do so while another nonteam legal alternative exists.
            reply=gold;assert act('vote',','.join(remaining),2)!=gold
            reset();first_bluff();notice('vote_result',text='平票，无人出局')
            text=act(day=2);assert _is_self_seer(text,me) and len(obj._tactics.checks)==1,text
        elif case=='counter':
            reset();speak(a,f'我是预言家。昨晚查验{mate}是狼人。今天建议投{mate}。')
            text=act();assert_safe(text);assert _is_self_seer(text,me),text
            assert obj._tactics.checks[0][1]==a and not calls
            for early in (f'我是预言家。昨晚查验{d}是好人。','我没有足够线索。'):
                reset();speak(a,early);reply='我先核对公开的说法。';assert act()==reply and len(calls)==1
            reset();speak(mate,f'我是预言家。昨晚查验{d}是好人。');speak(a,f'我是预言家。昨晚查验{mate}是狼人。')
            reply='我会核对两人的报验。';assert act()==reply and not obj._tactics.checks
            reset();speak(mate,f'我是预言家。昨晚查验{d}是好人。');speak(mate,'我撤回预言家身份。');speak(a,f'我是预言家。昨晚查验{mate}是狼人。')
            assert not _is_self_seer(act(),me)
        elif case=='charge':
            reset();speak(mate,f'我是预言家。昨晚查验{a}是狼人。今天建议投{a}。');speak(b,f'我今天投{a}。')
            text=act();assert_safe(text);assert not _is_self_seer(text,me) and obj._tactics.plans[1].kind=='charge',text
            assert public_vote_intent(text)==a and not calls,text
            assert act('vote',choices)==a and not calls
            # Recompute after the outgoing charge, before the first vote.
            reset();speak(mate,f'我是预言家。昨晚查验{a}是狼人。今天建议投{a}。');speak(b,f'我今天投{a}。')
            assert public_vote_intent(act())==a
            speak(mate,'我撤回预言家身份。');reply=c
            assert act('vote',choices)==c and len(calls)==1
            # No blind support after the reported check was withdrawn.
            reset();speak(mate,f'我是预言家。昨晚查验{a}是狼人。今天建议投{a}。');speak(mate,'我撤回预言家身份。');speak(b,f'我今天投{a}。')
            text=act();assert obj._tactics.plans[1].kind=='deep' and not _is_self_seer(text,me),text
        elif case=='cut':
            reset()
            for seat in (a,b,c,d):speak(seat,f'我今天投{mate}。')
            text=act();assert_safe(text);assert obj._tactics.plans[1].kind=='cut' and public_vote_intent(text)==mate,text
            assert act('vote',choices)==mate and not calls
            # A post-vote retry returns the canonical wire action even after
            # a new perception would otherwise revoke permission.
            speak(a,'我撤回主票。');assert act('vote',choices)==mate
            # A withdrawal BEFORE the first vote restores team protection.
            reset()
            for seat in (a,b,c,d):speak(seat,f'我今天投{mate}。')
            act();speak(a,'我撤回主票。');speak(b,f'改投{c}。');speak(a,f'我今天投{mate}。');reply=mate
            assert act('vote',choices) in (a,b,c,d)
            # A tie could be achieved: no deliberate sacrifice.
            reset()
            for seat in (a,b,c):speak(seat,f'我今天投{mate}。')
            speak(d,f'我今天投{a}。');reply=f'我今天投{mate}。';text=act()
            assert obj._tactics.plans[1].kind!='cut' and public_vote_intent(text)!=mate,text
            reply=mate;assert act('vote',choices)!=mate
            # Even unanimous later push cannot authorize an unannounced cut.
            reset();reply='我先听大家。';act()
            for seat in (a,b,c,d):speak(seat,f'我今天投{mate}。')
            reply=mate;assert act('vote',choices)!=mate
        elif case=='deep':
            reset();speak(a,f'我今天投{me}。');speak(b,f'我今天投{me}。');notice('vote',c,d)
            text=act();assert_safe(text);assert a in text and b in text and '具体依据' in text,text
            assert not _is_self_seer(text,me) and len(calls)==1
            for forbidden in ('PRIVATE_CANARY','RECEIPT_CANARY','你在本局是狼人','狼人队友','可信系统记录] 第1天'):
                assert forbidden not in calls[-1],(forbidden,calls[-1])
            reset();reply=f'我是{me}狼人。';text=act();assert text==_NEUTRAL_SPEECH,text
            reset();reply=f'我今天投{mate}。';assert public_vote_intent(act())!=mate
            reset();notice('vote',a,b);notice('vote',a,c);notice('vote',b,c)
            notice('vote_result',text='平票，无人出局');notice('night_info',text='平安夜',day=2)
            reply='我先核对公开证据。';assert act(day=2)==reply
            assert f'{b}→{c}' in calls[-1] and f'{a}→' not in calls[-1],calls[-1]
            reset();reply='我先核对公开证据。';assert act()==reply
            reset(mode='off');reply='我先核对公开证据。';assert act()==reply and obj._tactics is None
        elif case=='boundaries':
            reset(night=None);speak(mate,f'我今天投{a}。');speak(b,f'我今天投{a}。');reply='我先核对公开信息。'
            assert act()==reply and not obj._tactics.checks
            reset();notice('night_info',text=f'昨晚{c}出局');speak(mate,f'我今天投{a}。');speak(b,f'我今天投{a}。');reply='我先核对公开信息。'
            assert act()==reply and not obj._tactics.checks
            reset(known_mate=False);assert obj._tactics is None
            # Draft has no authority to advance the ledger.
            reset();speak(mate,f'我今天投{a}。');speak(b,f'我今天投{a}。')
            p=obj._tactics.propose(1);assert p.kind=='bluff' and not obj._tactics.checks
            obj._tactics.commit(1,'我先核对公开信息。');assert not obj._tactics.checks
            stale=obj._game_epoch;req=AgentReq(role='wolf',status='discuss',round=1,name=me,message=None)
            reset();obj.remember_public_speech(req,p.text,stale);assert not obj._tactics.checks
            reset();speak(mate,f'我今天投{a}。');speak(b,f'我今天投{a}。');notice('result',text='狼人阵营获胜');reply='我先核对公开信息。'
            assert act()==reply and not obj._tactics.checks
        elif case=='deadline':
            reset();speak(mate,f'我今天投{a}。');speak(b,f'我今天投{a}。')
            original=app.agent.interact
            def delayed(req):
                time.sleep(.2)
                return original(req)
            app.agent.interact=delayed;app._WOLF_ACTION_TIMEOUT_S=.04
            start=time.monotonic();text=act();elapsed=time.monotonic()-start
            assert elapsed<.18,(elapsed,text)
            assert obj._tactics.checks==((1,a,'狼人'),) and act()==text
            time.sleep(.25);assert act()==text and len(obj._tactics.checks)==1
            reset();assert not obj._tactics.checks
            app.agent.interact=original
        else:raise AssertionError(case)
print('WOLF TACTICS PASS',case)
'''

PURE=r'''
from collections import Counter
from itertools import product
from wolf.tactics import Table,Tactics
from vote_utils import public_vote_intent
from public_evidence import _is_self_seer
cases=0
for n in (5,6):
    alive=tuple(f'{i}号' for i in range(1,n+1));me,mate=alive[:2];good=alive[2:]
    for declarations in product(*[(None,)+tuple(t for t in alive if t!=s) for s in good]):
        intents=tuple((s,t) for s,t in zip(good,declarations) if t)
        table=Table(me,mate,alive,intents,good,(),(),(),())
        options=[tuple(t for t in alive if t!=s) if s not in good or s not in dict(intents) else (dict(intents)[s],) for s in alive]
        expected=False
        if declarations.count(mate)>=3:
            expected=all((lambda c:c[mate]>max(c[t] for t in alive if t!=mate))(Counter(p)) for p in product(*options))
        assert table.mate_unrescuable()==expected,(table,expected)
        cases+=1
print('CUT EXACT PASS',cases)
# Two independent actual tactics objects on the same observed public table.
a,b=Tactics('1号','2号'),Tactics('2号','1号')
for t in (a,b):
    t.ingest('night_info',1,None,'平安夜')
    t.ingest('discuss',1,'3号','我今天投4号。')
# Counterclaim from the first wolf; partner must not duplicate the claim.
a.ingest('discuss',1,'5号','我是预言家。昨晚查验2号是狼人。今天建议投2号。')
b.ingest('discuss',1,'5号','我是预言家。昨晚查验2号是狼人。今天建议投2号。')
p=a.propose(1);assert p.kind=='bluff',p
a.commit(1,p.text);b.ingest('discuss',1,'1号',p.text)
q=b.propose(1);assert q.kind!='bluff',q
print('TWO WOLF NO DOUBLE CLAIM PASS')
'''

class TestWolfTactics(unittest.TestCase):
    def run_case(self,case):
        env=dict(os.environ,PYTHONPATH=str(ROOT/'werewolf'),MODEL_NAME='offline-wolf-tactics',API_KEY='offline-test',BASE_URL='http://127.0.0.1:1',WEREWOLF_IFLOW_TRANSPORT_MODE='off',WEREWOLF_CORE_SHADOW='off',WEREWOLF_SHARED_INTEL='1',WEREWOLF_CSP_MODE='on',WEREWOLF_BAYES_MODE='on',DIAG_STATIC_ACTIONS='0',WOLF_FAKE_SEER_MODE='off',WOLF_TEAM_TACTICS='adaptive')
        p=subprocess.run([sys.executable,'-c',SCRIPT,case],cwd=ROOT,env=env,capture_output=True,encoding='utf-8',timeout=90)
        self.assertEqual(p.returncode,0,p.stdout+p.stderr)
        self.assertIn('WOLF TACTICS PASS '+case,p.stdout)
    def test_bluff_ledger(self):self.run_case('bluff')
    def test_counterclaim(self):self.run_case('counter')
    def test_charge(self):self.run_case('charge')
    def test_cut_wire(self):self.run_case('cut')
    def test_deepwater_privacy(self):self.run_case('deep')
    def test_boundaries(self):self.run_case('boundaries')
    def test_deadline(self):self.run_case('deadline')
    def test_exact_cut_and_no_double_claim(self):
        p=subprocess.run([sys.executable,'-c',PURE],cwd=ROOT,env=dict(os.environ,PYTHONPATH=str(ROOT/'werewolf')),capture_output=True,encoding='utf-8',timeout=30)
        self.assertEqual(p.returncode,0,p.stdout+p.stderr)
        self.assertIn('CUT EXACT PASS 1421',p.stdout)
        self.assertIn('TWO WOLF NO DOUBLE CLAIM PASS',p.stdout)
