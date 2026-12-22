"""Standalone wolf opening research: pure permutations and real SDK/ASGI."""
import os
import unittest
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
SCRIPT=r"""
import itertools, os, time, sys
from shared_strategy import SeatJournal, SEATS
from wolf.opening_play import propose
from wolf.tactics import Tactics
from public_evidence import _extract_seer_claims, _is_self_seer
from vote_utils import public_vote_intent

def journal(me, mate, events=(), night='平安夜'):
    j=SeatJournal('villager',me,'')
    if night is not None:j.ingest('night_info',None,night,1)
    for s,t in events:j.ingest('discuss',s,t,1)
    return j

if sys.argv[1]=='pure':
    cases=0
    for me,mate,a,b,c,d in itertools.permutations(SEATS):
        # A sole black report against either actual wolf.
        for victim in (me,mate):
            j=journal(me,mate,[(a,f'我是预言家。昨晚查验{victim}是狼人。今天建议投{victim}。')])
            before=tuple(j.events)
            result=propose(j,me,mate,1,'counter')
            assert result is not None,(me,mate,a,result)
            plan,kind=result
            assert kind=='counter' and plan.target==a and plan.checks==((1,a,'狼人'),)
            assert tuple(j.events)==before
            assert public_vote_intent(plan.text,round_no=1)==a
            assert _is_self_seer(plan.text,me)
            assert propose(j,me,mate,1,'off') is None
            cases+=1
        j=journal(me,mate,[(a,'我是普通村民。先听大家。')])
        assert propose(j,me,mate,1,'counter') is None
        p,k=propose(j,me,mate,1,'initiative')
        assert k=='initiative' and p.target==a
        assert p.checks==((1,a,'狼人'),)
        # No target when no previously heard civil claim.
        assert propose(journal(me,mate),me,mate,1,'initiative') is None
        assert propose(journal(me,mate,[(a,'我可能是普通村民。')]),me,mate,1,'initiative') is None
        assert propose(journal(me,mate,[(a,'我是普通村民。')],night=None),me,mate,1,'initiative') is None
        assert propose(journal(me,mate,[(a,'我是普通村民。')],night=f'{b}出局'),me,mate,1,'initiative') is None
        assert propose(journal(me,mate,[(a,'我是普通村民。'),(mate,f'我是预言家。昨晚查验{a}是狼人。')]),me,mate,1,'initiative') is None
        assert propose(journal(me,mate,[(a,'我是普通村民。'),(me,'我已发言。')]),me,mate,1,'initiative') is None
        j.ingest('vote',b,a,1)
        assert propose(j,me,mate,1,'initiative') is None
        cases+=1
    print('PURE PERMUTATIONS',cases)
else:
    from fastapi.testclient import TestClient
    from agent_build_sdk.model.werewolf_model import AgentReq
    from wolf.wolf_agent import _unsafe_public_wolf_speech
    import app
    obj=app.agent.role_agent_map['wolf']; calls=[]; reply=None
    def fake(prompt):
        calls.append(prompt);return reply
    obj.llm_caller=fake
    app._install_llm_probe(obj,'wolf')
    with TestClient(app.app) as client:
        def call(route,status,name=None,msg=None,day=1,ok=True):
            r=client.post('/agent/'+route,json=dict(role='wolf',status=status,round=day,name=name,message=msg))
            assert r.status_code==200,r.text
            res=r.json();assert res['success']==ok,res
            return res.get('result')
        def notice(status,name=None,msg=None,day=1):return call('perceive',status,name,msg,day)
        def act(status='discuss',msg=None,day=1):return call('interact',status,me,msg,day)
        def reset(mode='counter',adaptive='off',night='平安夜'):
            global reply
            calls.clear();reply='我会核对公开信息。'
            os.environ['WOLF_OPENING_PLAY']=mode
            os.environ['WOLF_TEAM_TACTICS']=adaptive
            assert client.post('/agent/init').json()['success']
            notice('start',me,'你的队友是'+mate)
            notice('night')
            notice('wolf_speech',mate,f'今晚刀{a}。PRIVATE_CANARY')
            if night is not None:notice('night_info',msg=night)
        def verify(p,target):
            assert len(p)<=210 and _is_self_seer(p,me) and not _unsafe_public_wolf_speech(p),p
            assert 'PRIVATE_CANARY' not in p and public_vote_intent(p,round_no=1)==target,p
            assert obj._tactics.checks==((1,target,'狼人'),)
        for shift in range(6):
            me,mate,a,b,c,d=[f'{(i+shift)%6+1}号' for i in range(6)]
            choices=','.join((mate,a,b,c,d))
            black=f'我是预言家。昨晚查验{me}是狼人。今天建议投{me}。'
            reset();notice('discuss',a,black)
            p=act();verify(p,a);assert not calls
            assert act()==p
            assert act('vote',choices)==a
            notice('vote_result',msg='平票，无人出局')
            notice('night',day=2);notice('night_info',msg='平安夜',day=2)
            p2=act(day=2);assert _is_self_seer(p2,me) and len(obj._tactics.checks)==2,p2
            assert act(day=2)==p2
            reset('initiative');notice('discuss',b,'我是普通村民。')
            p=act();verify(p,b)
            reset('off');notice('discuss',a,black)
            assert act()==reply and obj._tactics is None
            reset('counter','adaptive');notice('discuss',a,black)
            p=act();verify(p,a);assert not obj._opening_drafts
            reset('initiative');notice('discuss',mate,f'我是预言家。昨晚查验{a}是狼人。')
            notice('discuss',b,'我是普通村民。')
            assert act()==reply and obj._tactics is None
            reset('counter');notice('discuss',a,black)
            req=AgentReq(role='wolf',status='discuss',round=1,name=me,message=None)
            draft=obj._opening_text(req)
            assert draft and obj._tactics is None
            epoch=obj._game_epoch
            obj.remember_public_speech(req,reply,epoch)
            assert obj._tactics is None and obj._sent_public_speech[1]==reply
            reset();obj.remember_public_speech(req,draft,epoch)
            assert obj._tactics is None and not obj._sent_public_speech
            reset();notice('discuss',a,black)
            assert act(msg='发表遗言')==reply
            # Confirm timeout commits the same draft and ignores a late result.
            if shift==0:
                reset();notice('discuss',a,black)
                original=app.agent.interact
                def late(req):
                    time.sleep(.12);return original(req)
                app.agent.interact=late;old=app._WOLF_ACTION_TIMEOUT_S;app._WOLF_ACTION_TIMEOUT_S=.03
                try:
                    p=act();verify(p,a);time.sleep(.15);assert act()==p
                finally:app.agent.interact=original;app._WOLF_ACTION_TIMEOUT_S=old
        print('ASGI OPENING PASS')
"""
class TestOpening(unittest.TestCase):
    def run_case(self, name):
        env=dict(os.environ, PYTHONPATH=str(ROOT/'werewolf'), MODEL_NAME='offline-opening',
                 API_KEY='offline-test', BASE_URL='http://127.0.0.1:1',
                 WOLF_SOURCE_DAY='on', WOLF_SOURCE_NIGHT='on',
                 WOLF_FAKE_SEER_MODE='off', WOLF_TEAM_TACTICS='off',
                 WEREWOLF_IFLOW_TRANSPORT_MODE='off', DIAG_STATIC_ACTIONS='0')
        p=subprocess.run([sys.executable,'-c',SCRIPT,name],cwd=str(ROOT),env=env,
                         capture_output=True,text=True,encoding='utf-8',timeout=75)
        self.assertEqual(p.returncode,0,p.stdout+p.stderr[-12000:])
        self.assertIn('PASS' if name=='asgi' else 'PURE PERMUTATIONS 2160',p.stdout)
    def test_permutations(self):self.run_case('pure')
    def test_actual_asgi(self):self.run_case('asgi')
if __name__=='__main__':unittest.main()
