"""Different-target reports through actual SDK/ASGI and exact world tests."""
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
r.llm_caller=lambda p:calls.append(p) or raw
app._install_llm_probe(r,'villager')
with TestClient(app.app) as c:
 def send(route,status=None,name=None,text=None,day=1):
    res=c.post('/agent/'+route,json=dict(role='villager',status=status,name=name,message=text,round=day));assert res.status_code==200 and res.json()['success'],res.text
    return res.json().get('result')
 def reset(me):
    calls.clear();send('init');send('perceive','start',me);send('perceive','night_info',text='平安夜')
 def say(s,t,day=1):return send('perceive','discuss',s,t,day)
 def speech(day=1):return send('interact','discuss',me,day=day)
 def vote(day=1):return send('interact','vote',me,','.join(choices),day)
 def state(day=1):return r._state(day,choices)[1]
 for shift in range(6):
    me,a,b,x,y,z=[f'{(i+shift)%6+1}号' for i in range(6)];choices=[a,b,x,y,z];reset(me);raw=None
    case=sys.argv[1]
    if case=='ordinary':
        say(a,f'我是预言家。昨晚查验{x}是狼人。今天投{x}。')
        say(b,f'我是预言家。昨晚查验{y}是好人。今天投{a}。')
        cmp=state()['split_report'];assert cmp and all(q.worlds for q in cmp.accounts),cmp
        assert cmp.neither_worlds>0 and cmp.common_wolves==() and not cmp.refute,cmp
        assert set(cmp.intent_groups)=={(x,(a,)),(a,(b,))},cmp
        text=speech();assert all(q in text for q in (f'{a}报验{x}为狼人',f'{b}报验{y}为好人','未证实','不同人','不能只凭金水或查杀')),text
        assert public_vote_intent(text) is None and len(text)<=210,text
        assert len(calls)==1 and '不同对象的报验本身不互斥' in calls[-1],calls
        raw=f'我今天投{z}。';calls.clear();assert speech()==raw and len(calls)==1
        raw=z;assert vote()==z
    elif case=='refute':
        def false_reports():
            say(a,f'我是预言家。昨晚验{me}是狼人。今天投{me}。')
            say(b,f'我是预言家。昨晚验{x}是好人。今天投{a}。')
        false_reports();cmp=state()['split_report'];assert cmp.refute==a and cmp.support==(b,) and cmp.neither_worlds>0,cmp
        assert next(q for q in cmp.accounts if q.speaker==a).worlds==0
        text=speech();assert '真实身份矛盾' in text and '不能因此认定' in text and f'倾向投{a}' in text and not calls,text
        assert public_vote_intent(text) is None,text
        raw=None;assert vote()==a
        reset(me);false_reports();raw=z;assert vote()==z
        reset(me);false_reports();say(b,'我撤回主票。');assert state()['split_report_target'] is None
        reset(me);false_reports();r.remember_speech_plan(1,f'我今天投{z}。',r.game_epoch);raw=None;assert vote()==z
    elif case=='inconsistency':
        say(a,f'我是预言家。昨晚查验{x}是好人。今天投{x}。')
        say(b,f'我是预言家。昨晚查验{y}是狼人。今天投{y}。')
        cmp=state()['split_report'];assert all(q.worlds for q in cmp.accounts) and not cmp.refute,cmp
        text=speech();assert f'金水{x}' in text and '请解释' in text and '不能据此定狼' in text,text
        say(a,'我撤回主票。');assert not any(q.gold_vote for q in state()['split_report'].accounts)
        # Closed ballots only, and only for a gold already reported in that round.
        for voter,t in zip((me,a,b,x,y,z),(y,x,y,y,x,x)):send('perceive','vote',voter,t)
        send('perceive','vote_result',text='平票，无人出局');send('perceive','night_info',text='平安夜',day=2)
        assert (a,x,1) in state(2)['split_report'].prior_gold_votes
        send('perceive','vote',b,y,2);assert all(t[2]<2 for t in state(2)['split_report'].prior_gold_votes)
        reset(me);say(a,f'我是预言家。昨晚查验{x}是好人。昨晚查验{z}是好人。');say(b,f'我是预言家。昨晚验{y}是狼人。')
        cmp=state()['split_report'];assert next(q for q in cmp.accounts if q.speaker==a).worlds==0,cmp
        assert '超过已过夜数' in speech()
    elif case=='boundaries':
        say(a,f'我是预言家。昨晚验{x}是狼人。')
        say(b,f'我是预言家。昨晚验{y}，回执为空，我觉得他是好人。');assert state()['split_report'] is None
        say(b,f'昨晚查验{y}是好人。',2);assert state()['split_report'] is None
        say(b,f'昨晚查验{y}是好人。');assert state()['split_report']
        os.environ['VILLAGER_SPLIT_REPORT']='off';assert state()['split_report'] is None;os.environ['VILLAGER_SPLIT_REPORT']='on'
        say(z,'我是预言家。');assert state()['split_report'] is None
        reset(me);say(a,f'我是预言家。昨晚验{x}是狼人。');say(b,f'我是预言家。昨晚验{y}是好人。')
        say(b,'我撤回预言家身份。');assert state()['split_report'] is None
        reset(me);say(a,f'我是预言家。昨晚验{x}是狼人。');say(b,f'我是预言家。昨晚验{x}是好人。');assert state()['split_report'] is None and state()['report_duel']
        reset(me);assert state()['split_report'] is None
print('SPLIT PASS',case)
'''

class TestSplitReport(unittest.TestCase):
    def run_case(self,case):
        env=dict(os.environ,PYTHONPATH=str(ROOT/'werewolf'),MODEL_NAME='offline-split',API_KEY='offline-test',BASE_URL='http://127.0.0.1:1',WEREWOLF_IFLOW_TRANSPORT_MODE='off',WEREWOLF_SHARED_INTEL='1',WEREWOLF_CSP_MODE='on',WEREWOLF_BAYES_MODE='on',WEREWOLF_CORE_SHADOW='off',DIAG_STATIC_ACTIONS='0',VILLAGER_REPORT_DUEL='on',VILLAGER_SPLIT_REPORT='on',VILLAGER_CRISIS_DISCIPLINE='on',VILLAGER_TERMINAL_VOTE='off')
        p=subprocess.run([sys.executable,'-c',SCRIPT,case],env=env,cwd=ROOT,capture_output=True,encoding='utf-8',timeout=90)
        self.assertEqual(p.returncode,0,p.stdout+p.stderr)
        self.assertIn('SPLIT PASS '+case,p.stdout)
    def test_different_targets(self):self.run_case('ordinary')
    def test_self_refutation(self):self.run_case('refute')
    def test_vote_and_report_conflicts(self):self.run_case('inconsistency')
    def test_scope_and_reset(self):self.run_case('boundaries')
    def test_exact_worlds(self):
        # Exhaustive first-day pairs of distinct checked targets, all six
        # seats, both verdicts. Independent assignments via permutations.
        from itertools import permutations,product
        sys.path.insert(0,str(ROOT/'werewolf'))
        from villager.split_report import compare
        seats=tuple(f'{n}号' for n in range(1,7))
        for me in seats:
            others=tuple(s for s in seats if s!=me)
            worlds=[dict(zip(others,p),**{me:'villager'}) for p in set(permutations(('wolf','wolf','seer','witch','villager')))]
            for a,b in permutations(others,2):
                for x,y in product(seats,seats):
                    if x==a or y==b or x==y:continue
                    for v,u in product(('好人','狼人'),repeat=2):
                        claims=[dict(speaker=s,target=t,verdict=z,round=1,source=s+t,confidence='explicit') for s,t,z in ((a,x,v),(b,y,u))]
                        res=compare(me,1,others,claims,(a,b),{},())
                        self.assertIsNotNone(res)
                        matched={s:[w for w in worlds if w[s]=='seer' and (w[t]=='wolf')==(z=='狼人')] for s,t,z in ((a,x,v),(b,y,u))}
                        self.assertEqual(res.neither_worlds,60-sum(map(len,matched.values())))
                        for q in res.accounts:
                            self.assertEqual(q.worlds,len(matched[q.speaker]))
                            self.assertEqual(q.forced_wolves,tuple(sorted(t for t in others if matched[q.speaker] and all(w[t]=='wolf' for w in matched[q.speaker]))))
                        self.assertLessEqual(len(res.brief(me)),210)

    def test_day_two_conditional_limits(self):
        sys.path.insert(0,str(ROOT/'werewolf'))
        from villager.split_report import compare
        me,a,b,x,y,z=tuple(f'{n}号' for n in range(1,7))
        def claim(s,t,v,d):return dict(speaker=s,target=t,verdict=v,round=d,source=f'{s}/{t}/{d}',confidence='explicit')
        rows=[claim(a,x,'狼人',1),claim(a,y,'狼人',2),claim(b,x,'狼人',1),claim(b,z,'好人',2)]
        cmp=compare(me,2,[a,b,x,y,z],rows,(a,b),{},())
        self.assertEqual(cmp.common_wolves,(x,));self.assertGreater(cmp.neither_worlds,0)
        # Alive me,a,b,x: y is dead, so two original wolf reports may still
        # be feasible. Alive me,a,b,x,y (5) also admits two wolves. With
        # only four alive and both reported wolves alive, it cannot be true.
        cmp=compare(me,2,[a,b,x,y],rows,(a,b),{},(),(me,a,b,x,y))
        self.assertEqual(cmp.common_wolves,(x,))
        rows=[claim(a,x,'狼人',1),claim(a,y,'狼人',2),claim(b,me,'好人',1)]
        cmp=compare(me,2,[a,b,x],rows,(a,b),{},(),(me,a,b,x))
        self.assertGreater(cmp.accounts[0].worlds,0)
        rows=[claim(a,b,'狼人',1),claim(a,x,'狼人',2),claim(b,me,'好人',1)]
        cmp=compare(me,2,[a,b,x],rows,(a,b),{},(),(me,a,b,x))
        self.assertEqual(cmp.accounts[0].worlds,0);self.assertGreater(cmp.accounts[1].worlds,0)
        self.assertEqual(cmp.common_wolves,())
        self.assertIn('不相容',cmp.context())
