"""Concrete public coordination through actual SDK/ASGI plus exact counts."""
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
SCRIPT=r'''
import os,sys
from fastapi.testclient import TestClient
import app
from vote_utils import public_vote_intent
r=app.agent.role_agent_map['villager']; calls=[];raw=None
r.llm_caller=lambda prompt:calls.append(prompt) or raw
app._install_llm_probe(r,'villager')
with TestClient(app.app) as c:
 def send(route,status=None,name=None,text=None,day=1):
    res=c.post('/agent/'+route,json=dict(role='villager',status=status,name=name,message=text,round=day));assert res.status_code==200 and res.json()['success'],res.text
    return res.json().get('result')
 def notice(status,name=None,text=None,day=1):return send('perceive',status,name,text,day)
 def reset(me,night='平安夜'):
    calls.clear();send('init');notice('start',me)
    if night:notice('night_info',text=night)
 def say(s,t,day=1):return notice('discuss',s,t,day)
 def state(day=1,legal=None):return r._state(day,choices if legal is None else legal)[1]
 def speech(day=1):return send('interact','discuss',me,day=day)
 def vote(day=1):return send('interact','vote',me,','.join(choices),day)
 for shift in range(6):
    me,a,b,x,y,z=[f'{(i+shift)%6+1}号' for i in range(6)];choices=[a,b,x,y,z];reset(me);raw=None
    case=sys.argv[1]
    if case=='opening':
        say(a,f'平安夜说明{me}大概率被女巫保了，或者狼刀空了。')
        text=speech();assert f'{a}在平安夜具体推测我{me}' in text and '为什么能指到这个座位' in text and '不会仅凭这个猜测认定他是狼' in text,text
        assert not calls and public_vote_intent(text) is None,text
        for false in (f'如果平安夜说明{me}被女巫救了，我们再分析。',f'“平安夜说明{me}被女巫救了”是别人的猜测。',f'平安夜说明{x}可能被女巫保了。'):
            reset(me);say(a,false);assert '为什么能指到这个座位' not in speech(),false
        reset(me);say(a,f'我是女巫。平安夜说明{me}被女巫救了。');assert '为什么能指到这个座位' not in speech()
    elif case=='pressure':
        say(a,f'我今天投{me}。');say(b,f'我今天投{me}。');say(x,f'我今天投{a}。')
        board=state()['coordination'];assert board.supporters(me)==tuple(sorted((a,b))),board
        text=speech();assert all(v in text for v in (a,b,'已明确主张投我','哪条原话或哪张实票','独立比较证据','不因被踩就反踩')),text
        assert public_vote_intent(text) is None and len(calls)==1,text
        assert '至少须改变的现有公开票向数' in calls[-1] and '不是实际投票' in calls[-1]
        raw=f'我今天投{x}。';calls.clear();assert speech()==raw and len(calls)==1
        say(b,'我撤回主票。');assert state()['coordination'].supporters(me)==(a,)
        say(b,f'如果{me}是狼，我今天投{me}。');assert state()['coordination'].supporters(me)==(a,)
        say(b,f'“我今天投{me}”是别人的话。');assert state()['coordination'].supporters(me)==(a,)
    elif case=='correction':
        # Day 1 actual 3:3 with all alive; the self-vote is verified only
        # after the host closes the ballot. Day 2 no deaths.
        def history(close=True,conflict=False):
            for voter,target in zip((me,a,b,x,y,z),(a,b,a,b,a,b)):notice('vote',voter,target)
            if conflict:notice('vote',me,b)
            if close:notice('vote_result',text='平票，无人出局')
            notice('night_info',text='平安夜',day=2)
        history();say(b,f'{me}昨天投了{y}，所以像狼。我今天投{me}。',2)
        text=speech(2);assert f'{b}称我上轮投{y}' in text and f'已结算记录中我的票给了{a}' in text and '按正确票型重新解释' in text and not calls,text
        assert public_vote_intent(text,round_no=2) is None,text
        raw=z;assert vote(2)==z
        for statement in (f'{me}昨天投了{y}？我今天投{me}。',f'假设{me}昨天投了{y}。我今天投{me}。',f'“{me}昨天投了{y}”只是别人的话。我今天投{me}。',f'{me}昨天投了{y}。更正，他投{a}。我今天投{me}。'):
            reset(me);history();say(b,statement,2);assert not state(2)['coordination'].corrections,statement
        reset(me);history(conflict=True);say(b,f'{me}昨天投了{y}。我今天投{me}。',2);assert not state(2)['coordination'].corrections
        reset(me);history(close=False);say(b,f'{me}昨天投了{y}。我今天投{me}。',2);assert state(2)['coordination'] is None
    elif case=='refute':
        # Three claimants, so R10/R11 two-claimant selectors do not apply.
        # The only new vote premise is a sourced false check of own known role.
        def setup():
            say(a,f'我是预言家。昨晚查验{me}是狼人。')
            say(b,f'我是预言家。昨晚查验{x}是好人。')
            say(x,'我是预言家。')
            say(y,f'我今天投{me}。');say(z,f'我今天投{a}。')
        setup();board=state()['coordination'];assert board.refute==a,board
        assert r._decide_vote(None,choices,state(),[],me)[0]==a,state()
        assert r._decide_vote(None,choices,state(),[],me)[1]=='supported_self_refutation_coordination',state()
        text=speech();assert f'{a}亲口报验我是狼人' in text and f'{z}已明确主张投{a}' in text and '至少2票' in text and '请' in text,text
        assert public_vote_intent(text) is None and len(text)<=210,text
        assert vote()==a
        reset(me);setup();raw=y;assert vote()==y
        reset(me);setup();r.remember_speech_plan(1,f'我今天投{y}。',r.game_epoch);raw=None;assert vote()==y
        reset(me);setup();say(z,'我撤回主票。');assert state()['coordination'].refute is None;assert vote()==y
        reset(me);setup();say(a,'我撤回预言家身份。');assert state()['coordination'].refute is None
    elif case=='boundaries':
        say(a,f'我今天投{b}。');say(b,f'我今天投{x}。');say(x,f'我今天投{b}。')
        board=state()['coordination'];assert board and len(board.intents)==3
        from villager.coordination import enrich
        raw=f'我今天暂投{b}。这是需要核对的依据。'
        text=enrich(raw,board);assert '至少3票' in text and public_vote_intent(text)==b,text
        assert state(legal=choices[:-1])['coordination'] is None
        notice('vote',y,b,1);assert state()['coordination'].intents==board.intents
        notice('night_info',text=f'昨晚{z}出局了');assert state()['coordination'] is None
        reset(me,night=None);assert state()['coordination'] is None
        reset(me);say(a,f'我今天投{b}。');os.environ['VILLAGER_PUBLIC_COORDINATION']='off';assert state()['coordination'] is None;os.environ['VILLAGER_PUBLIC_COORDINATION']='on'
        notice('result',text='狼人阵营获胜');assert state()['coordination'] is None
        reset(me);assert not state()['coordination'].intents
print('COORDINATION PASS',case)
'''

class TestPublicCoordination(unittest.TestCase):
    def run_case(self,case):
        env=dict(os.environ,PYTHONPATH=str(ROOT/'werewolf'),MODEL_NAME='offline-coordination',API_KEY='offline-test',BASE_URL='http://127.0.0.1:1',WEREWOLF_IFLOW_TRANSPORT_MODE='off',WEREWOLF_SHARED_INTEL='1',WEREWOLF_CSP_MODE='on',WEREWOLF_BAYES_MODE='on',WEREWOLF_CORE_SHADOW='off',DIAG_STATIC_ACTIONS='0',VILLAGER_PUBLIC_COORDINATION='on',VILLAGER_REPORT_DUEL='on',VILLAGER_SPLIT_REPORT='on',VILLAGER_CRISIS_DISCIPLINE='on',VILLAGER_TERMINAL_VOTE='off',VILLAGER_COHERENT_SEER_VOTE='0')
        p=subprocess.run([sys.executable,'-c',SCRIPT,case],env=env,cwd=ROOT,capture_output=True,encoding='utf-8',timeout=90)
        self.assertEqual(p.returncode,0,p.stdout+p.stderr)
        self.assertIn('COORDINATION PASS '+case,p.stdout)
    def test_targeted_opening(self):self.run_case('opening')
    def test_pressure_and_prompt(self):self.run_case('pressure')
    def test_fact_correction(self):self.run_case('correction')
    def test_supported_refutation(self):self.run_case('refute')
    def test_scope_and_reachability(self):self.run_case('boundaries')
    def test_exact_minimum_changes(self):
        # An independent brute force check over all 3/4-seat declared profiles
        # and a deterministic sample of 5/6-seat partial declaration profiles.
        from itertools import product
        from collections import Counter
        import random
        sys.path.insert(0,str(ROOT/'werewolf'))
        from villager.coordination import minimum_changes
        rng=random.Random(765999)
        samples=0
        for n in (3,4,5,6):
            alive=tuple(f'{i}号' for i in range(1,n+1));me=alive[0];choices=alive[1:]
            options=[tuple(s for s in alive if s!=v) for v in choices]
            profiles=list(product(*options)); all_decls=list(product(*[(None,)+o for o in options]))
            declared_profiles=all_decls if n<=4 else rng.sample(all_decls,30)
            for declaration in declared_profiles:
                pairs=tuple((v,t) for v,t in zip(choices,declaration) if t)
                costs={t:len(pairs)+1 for t in choices};safe=len(pairs)+1
                for target in choices:
                    for profile in profiles:
                        count=Counter((target,)+profile);winners=[s for s,v in count.items() if v==max(count.values())]
                        cost=sum(bool(d) and d!=t for d,t in zip(declaration,profile))
                        if winners==[target]:costs[target]=min(costs[target],cost)
                        if winners!=[me]:safe=min(safe,cost)
                self.assertEqual(minimum_changes(alive,me,pairs),(tuple(sorted(costs.items())),safe))
                samples+=1
        self.assertEqual(samples,133)
