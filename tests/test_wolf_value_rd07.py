"""RD07 pure math, legal view and real SDK/ASGI boundary tests."""
import os, subprocess, sys, unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SCRIPT=r'''
import os,sys,itertools,math,time
from collections import Counter
from shared_strategy import SeatJournal, SEATS
from wolf import wolf_value as w
from vote_utils import public_vote_intent

def journal(me,mate,events=(),night='平安夜'):
    j=SeatJournal('wolf',me,mate)
    if night is not None:j.ingest('night_info',None,night,1)
    for p,t in events:j.ingest('discuss',p,t,1)
    return j
if sys.argv[1]=='pure':
    checks=0;times=[]
    for shift in range(6):
        me,mate,a,b,c,d=SEATS[shift:]+SEATS[:shift]
        j=journal(me,mate,[(a,f'我今天投{b}。')]);j.ingest('wolf_speech',mate,'PRIVATE_CANARY',1)
        s=w.snapshot(j,me,mate,1,'discuss');before=tuple(j.events)
        t=time.perf_counter();text=w.propose_speech(s);times.append(time.perf_counter()-t)
        assert text and public_vote_intent(text,round_no=1)==b and 'PRIVATE_CANARY' not in text and len(text)<=210
        assert before==tuple(j.events) and s.team=={me,mate}
        assert w.snapshot(journal(me,mate,night=None),me,mate,1,'discuss') is None
        assert w.snapshot(j,mate,me,1,'discuss') is None
        j.ingest('discuss',me,text,1);assert w.propose_speech(w.snapshot(j,me,mate,1,'discuss')) is None
        j.ingest('vote',a,b,1);assert w.snapshot(j,me,mate,1,'vote') is None
        j=journal(me,mate);j.ingest('night_info',None,'平安夜',2);assert w.snapshot(j,me,mate,1,'vote') is None
        j=journal(me,mate);j.ingest('night_info',None,f'{a}出局',1);assert w.snapshot(j,me,mate,1,'vote') is None
        j=journal(me,mate,[(me,f'我今天投{b}。'),(mate,f'我今天投{d}。'),(a,f'我今天投{mate}。'),(b,f'我今天投{me}。'),(c,f'我今天投{b}。'),(d,f'我今天投{me}。')])
        s=w.snapshot(j,me,mate,1,'vote');choices=[a,b,c,d]
        assert w.choose_vote(s,choices,c)==b and w.choose_vote_risk(s,choices,c)==b
        assert w.choose_vote(s,choices[:-1],c)==c and w.choose_vote_risk(s,choices[:-1],c)==c
        assert w.choose_vote(s,choices,mate)==mate and w.choose_vote_risk(s,choices,me)==me
        # Check exact count-state integration against independent Cartesian brute force.
        for n,dead in ((6,()),(5,(mate,)),(4,(mate,d)),(3,(mate,c,d))):
            from dataclasses import replace
            f=replace(s,alive=tuple(x for x in s.alive if x not in dead))
            options=[x for x in f.alive if x not in f.team]
            pv=w.outcome_probs(f,options,.20);av=w.action_values(f,options,.20)
            voters=[x for x in f.alive if x!=me];dist=[w.distribution(f,x,.20) for x in voters];out={x:Counter() for x in options};values=Counter()
            for comb in itertools.product(*[list(p) for p in dist]):
                mass=math.prod(p[u] for p,u in zip(dist,comb));cnt=Counter(x for x in comb if x is not None)
                for x in options:
                    cc=cnt.copy();cc[x]+=1;top=[t for t,v in cc.items() if v==max(cc.values())];e=top[0] if len(top)==1 else None
                    key='tie' if e is None else 'wolf' if e in f.team else 'good';out[x][key]+=mass
                    nw=len(f.live_team)-int(e in f.team);ng=len(f.alive)-len(f.live_team)-int(e is not None and e not in f.team)
                    values[x]+=mass*w.outcome_value(f.day,nw,ng)
            for x in options:
                assert abs(sum(pv[x].values())-1)<1e-10
                for k in pv[x]:assert abs(pv[x][k]-out[x][k])<1e-10
                assert abs(av[x]-values[x])<1e-10;checks+=1
        good=f'今天我投{a}。';bad=f'请{me}解释自己的发言。';badge=f'警徽流先验{a}，再验{b}。';quote=f'{a}说：“{bad}”'+good
        assert w.narrative_guard(bad+good,me,1)==good
        assert w.narrative_guard(badge+good,me,1)==good
        assert w.narrative_guard(quote,me,1)==quote
        assert w.narrative_guard(f'请{me}解释自己的发言，并请{b}回答。',me,1)==f'请{me}解释自己的发言，并请{b}回答。'
        assert w.narrative_guard(f'我今天投{me}。',me,1)==''
        # A complete settled day enables lone-wolf night; no fabricated census.
        j=journal(me,mate,[(a,f'我今天投{mate}。'),(b,f'我今天投{a}。')]);j.ingest('vote',a,mate,1);j.ingest('vote',b,a,1);j.ingest('vote_result',mate,f'{mate}出局',1);j.ingest('night',None,'',2)
        s=w.snapshot(j,me,mate,2,'skill');assert s and s.live_team=={me}
        nv=w.night_values(s,choices);assert set(nv)==set(choices) and all(math.isfinite(v) for v in nv.values())
        assert not w.night_values(s,choices[:-1]);assert w.choose_night(s,choices,me)==me
    for adaptive, fake in itertools.product(('off','adaptive','unknown'),('off','opportunistic','unknown')):
        os.environ.update(WOLF_TEAM_TACTICS=adaptive,WOLF_FAKE_SEER_MODE=fake,WOLF_RD07_MODE='combined')
        for mode in ('speech','vote','risk','night','guard'):
            assert w.active(mode)==(adaptive==fake=='off');checks+=1
    print('PURE PASS',checks-45,'exhaustive candidate values; 45 mode isolation checks; max speech ms',max(times)*1000)
else:
    def audit(event,args):
        if event in ('socket.connect','socket.getaddrinfo','socket.gethostbyname','socket.gethostbyname_ex','socket.sendto'):raise RuntimeError('network disabled')
    sys.addaudithook(audit)
    from fastapi.testclient import TestClient
    from wolf.wolf_agent import _unsafe_public_wolf_speech
    import app
    obj=app.agent.role_agent_map['wolf'];calls=[];behavior={'answer':None,'kind':'timely'}
    def fake(prompt):
        calls.append(prompt)
        if behavior['kind']=='late':time.sleep(.20)
        if behavior['kind']=='error':raise RuntimeError('provider fault')
        return behavior['answer']
    obj.llm_caller=fake;app._install_llm_probe(obj,'wolf');app._WOLF_LLM_TIMEOUT_S=.035;app._WOLF_ACTION_TIMEOUT_S=.8
    checks=0
    with TestClient(app.app) as client:
        def call(route,status=None,name=None,msg=None,day=1,ok=True):
            r=client.post('/agent/'+route,json={} if route=='init' else dict(role='wolf',status=status,round=day,name=name,message=msg));assert r.status_code==200,r.text;res=r.json();assert res['success']==ok,res;return res.get('result')
        def notice(st,name=None,msg=None,day=1):return call('perceive',st,name,msg,day)
        def act(st='discuss',msg=None,day=1):return call('interact',st,me,msg,day)
        def reset(mode):
            os.environ['WOLF_RD07_MODE']=mode;calls.clear();behavior.update(answer='我会核对公开信息。',kind='timely');call('init');notice('start',me,'你的队友是'+mate);notice('night');notice('wolf_speech',mate,'PRIVATE_CANARY');notice('night_info',msg='平安夜')
        for shift in range(6):
            me,mate,a,b,c,d=SEATS[shift:]+SEATS[:shift];legal=','.join((mate,a,b,c,d));choices=[a,b,c,d]
            reset('speech');notice('discuss',a,f'我今天投{b}。');p=act();assert p and public_vote_intent(p,round_no=1)==b and not calls and not _unsafe_public_wolf_speech(p) and 'PRIVATE_CANARY' not in p,p
            notice('discuss',c,'我需要更多信息。');assert act()==p;checks+=2
            reset('off');notice('discuss',a,f'我今天投{b}。');assert act()==behavior['answer'] and len(calls)==1;checks+=1
            reset('combined');notice('discuss',a,f'我是预言家。昨晚查验{me}是狼人。今天建议投{me}。');p=act();assert p.startswith('我是预言家。') and not calls and obj._tactics is not None;assert act('vote',legal)==a;checks+=2
            reset('guard');behavior['answer']=f'请{me}解释自己的发言。今天我投{a}。';assert act()==f'今天我投{a}。';checks+=1
            for mode in ('vote','risk'):
                reset(mode)
                for v,t in ((me,b),(mate,d),(a,mate),(b,me),(c,b),(d,me)):notice('discuss',v,f'我今天投{t}。')
                behavior['answer']=c
                assert act('vote',legal)==b,(mode,me,act('vote',legal));checks+=1
            # Fully legal guard/fallback in all response modes, new story and ordinary model paths.
            for kind in ('timely','error','late'):
                reset('combined');behavior.update(kind=kind,answer=c);notice('discuss',a,'我暂时需要更多信息。')
                p=act();assert isinstance(p,str) and p and not _unsafe_public_wolf_speech(p);checks+=1
                if kind=='late':time.sleep(.22)
                behavior['answer']=me;v=act('vote',legal);assert v in choices,(kind,v);checks+=1
                if kind=='late':time.sleep(.22)
            reset('speech');notice('discuss',a,f'我今天投{b}。');original=app.agent.interact;old=app._WOLF_ACTION_TIMEOUT_S
            def delayed(req):time.sleep(.16);return original(req)
            app.agent.interact=delayed;app._WOLF_ACTION_TIMEOUT_S=.045
            try:
                p=act();assert public_vote_intent(p,round_no=1)==b and not calls;p2=act();assert p2==p;time.sleep(.20);assert act()==p;checks+=3
            finally:app.agent.interact=original;app._WOLF_ACTION_TIMEOUT_S=old
    print('ASGI PASS',checks)
'''
class TestWolfValue(unittest.TestCase):
    def run_case(self,mode):
        env=dict(os.environ,PYTHONPATH=str(ROOT/'werewolf'),MODEL_NAME='offline-rd07',API_KEY='synthetic-only',BASE_URL='http://127.0.0.1:1',WOLF_RD07_MODE='off',WOLF_OPENING_PLAY='counter',WOLF_SOURCE_DAY='on',WOLF_SOURCE_NIGHT='on',WOLF_TEAM_TACTICS='off',WOLF_FAKE_SEER_MODE='off',WEREWOLF_IFLOW_TRANSPORT_MODE='off',DIAG_STATIC_ACTIONS='0',NO_PROXY='*',no_proxy='*')
        r=subprocess.run([sys.executable,'-c',SCRIPT,mode],cwd=ROOT,env=env,capture_output=True,text=True,timeout=120)
        print(r.stdout)
        self.assertEqual(r.returncode,0,r.stdout+r.stderr[-10000:]);self.assertIn('PASS',r.stdout)
    def test_exhaustive(self):self.run_case('pure')
    def test_actual_sdk(self):self.run_case('asgi')
if __name__=='__main__':unittest.main()
