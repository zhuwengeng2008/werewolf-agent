"""R18.1 public-only relational evidence and real ASGI isolation."""
import os
from pathlib import Path
import subprocess
import sys
import unittest
ROOT=Path(__file__).resolve().parents[1]
PURE=r'''
from dataclasses import replace
from types import SimpleNamespace
from shared_strategy import SharedStrategy, SEATS
from relationship_evidence import analyze

def prefix(shift=0,role='villager'):
    seats=[SEATS[(i+shift)%6] for i in range(6)]
    store=SharedStrategy();store.ingest(role,'start',seats[0])
    def send(status,name=None,text=None,day=1):return store.ingest(role,status,name,text,day)
    send('night_info',text='平安夜')
    return store,send,seats

def report(store,day=1):
    snap=store.freeze_vote('villager',day);assert snap is not None
    r=analyze(snap,day);ids={x.id for x in r.atoms}
    assert len(ids)==len(r.atoms) and len(set(r.relations))==len(r.relations)
    assert all(x.sources and set(x.sources)<=ids and len(set(x.sources))==len(x.sources) and x.alternatives for x in r.relations)
    return r

def kinds(r):return {x.kind for x in r.relations}
'''
RELATIONS=r'''
for shift in range(6):
    store,send,(a,b,c,d,e,f)=prefix(shift)
    send('discuss',b,f'我支持{c}。我今天投{d}。')
    send('discuss',b,f'我明确支持{c}。')
    send('discuss',c,f'我保护{b}。')
    send('discuss',d,f'我怀疑{e}。')
    send('discuss',e,f'我质疑{d}。')
    send('discuss',f,f'我是预言家。昨晚查验{d}是狼人。')
    r=report(store)
    assert {'mutual_support','mutual_attack','claimed_alignment'}<=kinds(r),r
    atom=[x for x in r.atoms if x.actor==b and x.kind=='support']
    assert len(atom)==1 and atom[0].source<atom[0].last_source,atom
    assert not any(x.kind=='ballot' for x in r.atoms)
    send('discuss',b,'我撤回之前的站边。');send('discuss',f,'我不是预言家。')
    r=report(store)
    assert not {'mutual_support','claimed_alignment'} & kinds(r),r
    # Realistic public focus versus report, distinct from a confirmed vote.
    send('discuss',a,f'我是预言家，昨晚查验{d}是狼人。建议本轮优先投{d}，请核对。')
    send('discuss',c,f'我今天投{d}。请大家归票{d}。')
    send('discuss',e,f'建议今天先出{d}，再复盘。')
    r=report(store)
    assert {'shared_public_focus','focus_matches_black_claim'}<=kinds(r),r
    assert not any(x.kind=='ballot' for x in r.atoms)
    assert len([x for x in r.atoms if x.actor==c and x.kind in ('intent','public_focus')])==1
    send('discuss',e,f'如果今天有人查杀{d}，我投{d}。')
    send('discuss',c,f'我今天投{d}。我不再投{d}。')
    r=report(store)
    assert not any(x.kind=='shared_public_focus' and (e in x.actors or c in x.actors) for x in r.relations),r
'''
BALLOTS=r'''
for shift in range(6):
  for bad in ('none','missing','conflict','wrong_result','unclosed','dead_target','late'):
    store,send,(a,b,c,d,e,f)=prefix(shift)
    send('discuss',b,f'我今天投{e}。')
    send('discuss',c,f'我支持{b}。')
    votes={a:d,b:d,c:d,d:e,e:f,f:e}
    for voter,target in votes.items():
        if bad in ('missing','late') and voter==c:continue
        send('vote',voter,target);send('vote',voter,target)
    if bad=='conflict':send('vote',c,f)
    if bad=='dead_target':send('vote',f,'7号')
    if bad!='unclosed':send('vote_result',d if bad!='wrong_result' else e,(d if bad!='wrong_result' else e)+'被投票出局')
    send('night_info',text='平安夜',day=2)
    if bad=='late':send('vote',c,d)
    send('discuss',d,f'我怀疑{a}。',day=1)
    send('discuss',b,f'我支持{c}。',day=2)
    send('vote',b,c,day=2);send('discuss',f,f'我知道昨晚女巫救了{a}。',day=3)
    send('skill_result',e,e+'是狼人',day=2)
    r=report(store,2)
    assert not any(x.day>2 or x.kind=='ballot' and x.day==2 for x in r.atoms),r
    if bad=='none':
        assert r.complete_ballot_days==(1,),r
        assert len([x for x in r.atoms if x.kind=='ballot'])==6
        assert {'co_vote','pivotal_vote','intent_ballot_change'}<=kinds(r),r
        assert all(len(x.sources)==6 and x.counterfactual[2]!=x.counterfactual[3] for x in r.relations if x.kind=='pivotal_vote')
    else:assert r.incomplete_ballot_days==(1,) and not any(x.kind=='ballot' for x in r.atoms),(bad,r)
'''
LANGUAGE=r'''
for shift in range(6):
    store,send,(a,b,c,d,e,f)=prefix(shift)
    send('discuss',b,f'如果我是预言家。我支持{c}。');send('discuss',c,f'“我支持{b}”。')
    send('discuss',b,f'我支持{c}吗？');send('discuss',c,f'{d}说：我支持{b}。')
    send('discuss',d,f'我支持{e}。我反对{e}。');send('discuss',e,f'我支持{d}。')
    assert 'mutual_support' not in kinds(report(store))
    send('discuss',b,f'我是平民。我知道昨晚女巫救了{f}。')
    send('discuss',c,f'我是女巫。昨晚我救了{a}。')
    send('discuss',d,f'我是平民。我知道昨晚女巫救了{a}。')
    send('discuss',e,f'{b}站错边，所以是狼人。{c}站错边，所以是好人。')
    r=report(store)
    assert [x.actors for x in r.relations if x.kind=='source_question']==[(b,)],r
    assert 'criterion_asymmetry' in kinds(r),r
    assert all(x.strength=='weak' for x in r.relations if x.kind in ('source_question','criterion_asymmetry'))
    snap=store.freeze_vote('villager',1)
    extra=replace(snap.events[-1],index=999,status='skill_result',name=f,text=f+'是狼人')
    fake=SimpleNamespace(seat=a,role='seer',teammate=e,events=snap.events+(extra,))
    assert analyze(fake,1)==r
    send('vote_result',text='平票，无人出局');send('night_info',text='平安夜',day=2)
    send('discuss',e,f'我支持{d}。',day=2)
    assert 'repeated_support' in kinds(report(store,2))
    send('discuss',e,f'我怀疑{d}。',day=2)
    assert 'stance_change' in kinds(report(store,2))
    old=store.freeze_vote('villager',2);store.ingest('villager','start',a)
    assert not store.is_current(old) and not report(store).atoms
'''
WORKER=r'''
import threading
from unittest.mock import patch
from core_vote_shadow import VoteShadow
class Sink:
    def __init__(self):self.rows=[]
    def info(self,*args):self.rows.append(args)
    def warning(self,*args):self.rows.append(args)
store,send,(a,b,c,d,e,f)=prefix();send('discuss',b,f'我支持{c}。');send('discuss',c,f'我支持{b}。')
sink=Sink();shadow=VoteShadow(store,sink,core_enabled=False,relations_enabled=True)
obs=shadow.capture('villager',a,1,SEATS,None);assert obs
assert not shadow.capture('wolf',a,1,SEATS,None)
entered=threading.Event();release=threading.Event()
def blocked(*args):
    entered.set();assert release.wait(5);return analyze(*args)
with patch('relationship_evidence.analyze',blocked):
    shadow.submit(obs,b,request_id=1);assert entered.wait(3)
    shadow.submit(obs,c,request_id=2);assert not shadow._slot.acquire(blocking=False)
    store.ingest('villager','start',a);release.set()
    assert shadow._slot.acquire(timeout=4);shadow._slot.release();assert not sink.rows,sink.rows
send('night_info',text='平安夜');send('discuss',b,f'我支持{c}。');send('discuss',c,f'我支持{b}。')
obs=shadow.capture('villager',a,1,SEATS,None)
shadow.submit(obs,b);assert shadow._slot.acquire(timeout=4);shadow._slot.release()
assert len(sink.rows)==1
shadow.submit(obs,b);assert shadow._slot.acquire(timeout=4);shadow._slot.release();assert len(sink.rows)==1
with patch('relationship_evidence.analyze',side_effect=RuntimeError('do not log raw')):
    shadow.submit(obs,c);assert shadow._slot.acquire(timeout=4);shadow._slot.release()
assert sink.rows[-1][0].startswith('[RELATION-SHADOW-SKIP]') and 'do not log raw' not in str(sink.rows)
'''
HTTP=r'''
import os,json,logging,secrets
from fastapi.testclient import TestClient
import app
from shared_strategy import SEATS
secrets.choice=lambda seq:sorted(seq)[0]
log=[];prompts=[];output=[]
class Sink(logging.Handler):
    def emit(self,record):
        msg=record.getMessage()
        if '[RELATION-SHADOW]' in msg:log.append(json.loads(msg.split('[RELATION-SHADOW] ',1)[1]))
app.logger.addHandler(Sink())
mode=os.environ['WEREWOLF_RELATION_SHADOW']
with TestClient(app.app) as client:
    def send(route,role,status=None,name=None,text=None,day=1):
        data=client.post('/agent/'+route,json=dict(role=role,status=status,name=name,message=text,round=day)).json()
        assert data['success'],data
        return data
    for role in ('villager','witch','seer'):
      for shift in range(6):
       for timely in (True,False):
        a,b,c,d,e,f=[SEATS[(i+shift)%6] for i in range(6)]
        send('init',role);send('perceive',role,'start',a)
        obj=app.agent.role_agent_map[role]
        def model(prompt):
            prompts.append(prompt);return b if timely else None
        obj.llm_caller=model;app._install_llm_probe(obj,role)
        send('perceive',role,'night_info',text='平安夜')
        send('perceive',role,'discuss',b,f'我支持{c}。');send('perceive',role,'discuss',c,f'我支持{b}。')
        send('perceive',role,'discuss',e,f'我是预言家。昨晚查验{d}是狼人。')
        x=send('interact',role,'vote',a,','.join(SEATS));assert x['result'] in SEATS and x['result']!=a,x
        output.append(x)
        shadow=app._CORE_VOTE_SHADOW
        if shadow is not None:assert shadow._slot.acquire(timeout=4);shadow._slot.release()
        if mode=='shadow':
            assert log and log[-1]['kinds'].get('mutual_support')==1,log
            assert 'claimed_alignment' in log[-1]['kinds'] and '我是预言家' not in str(log[-1])
        assert app._CURRENT_INTERACTION.get() is None
    if mode=='shadow':assert len(log)==36,len(log)
    else:assert not log
print(json.dumps(dict(actions=output,prompts=prompts),ensure_ascii=False))
'''
class TestR181(unittest.TestCase):
    def run_code(self,code,mode='off',core='off'):
        env=dict(os.environ,PYTHONPATH=str(ROOT/'werewolf'),MODEL_NAME='offline-r181',API_KEY='offline-test',BASE_URL='http://127.0.0.1:1',WEREWOLF_SHARED_INTEL='1',WEREWOLF_CORE_SHADOW=core,WEREWOLF_RELATION_SHADOW=mode,WEREWOLF_BAYES_MODE='off',WEREWOLF_CSP_MODE='off',DIAG_STATIC_ACTIONS='0',WEREWOLF_IFLOW_TRANSPORT_MODE='off')
        result=subprocess.run([sys.executable,'-c',code],cwd=ROOT,env=env,encoding='utf-8',capture_output=True,timeout=120)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
        return result.stdout.strip().splitlines()[-1] if result.stdout.strip() else ''
    def test_relations_and_retraction(self):self.run_code(PURE+RELATIONS)
    def test_settled_ballot_counterfactuals(self):self.run_code(PURE+BALLOTS)
    def test_language_and_cross_game_privacy(self):self.run_code(PURE+LANGUAGE)
    def test_worker_single_slot_and_reset(self):self.run_code(PURE+WORKER)
    def test_asgi_all_good_roles_seats_and_model_parity(self):
        off=self.run_code(HTTP)
        self.assertEqual(off,self.run_code(HTTP,'shadow'))
        self.assertEqual(self.run_code(HTTP,'off','shadow'),self.run_code(HTTP,'shadow','shadow'))
if __name__=='__main__':unittest.main()
