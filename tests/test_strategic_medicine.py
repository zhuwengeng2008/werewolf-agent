"""Actual SDK/ASGI medicine tests; no remote model or hidden role input."""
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
case=sys.argv[1]
obj=app.agent.role_agent_map['witch']; calls=[]
obj.llm_caller=lambda p:calls.append(p) or None
app._install_llm_probe(obj,'witch')
with TestClient(app.app) as client:
 def send(route,status,name=None,text=None,day=1):
    r=client.post('/agent/'+route,json=dict(role='witch',status=status,round=day,name=name,message=text))
    assert r.status_code==200,r.text
    data=r.json();assert data['success'],data;return data.get('result')
 def notice(status,name=None,text=None,day=1):return send('perceive',status,name,text,day)
 def say(s,t,day=1):return notice('discuss',s,t,day)
 def act(text,day=2):return send('interact','skill',me,text,day)
 def reset():
    calls.clear();assert client.post('/agent/init').json()['success'];notice('start',me);notice('night')
 def setup(variant='good'):
    reset();rescue=c if variant=='rescue_candidate' else d if variant=='other_rescue' else a
    assert act(f'今晚{rescue}被杀，解药可用，毒药可用。',1)=='救'+rescue
    if variant!='missing_receipt':notice('skill_result',text=f'女巫救了【{rescue}】')
    if variant!='missing_dawn':notice('night_info',text='平安夜')
    report=f'我是预言家。昨晚查验{b}是狼人。今天建议投{b}。'
    if variant!='late_report':say(a,report)
    if variant=='third_claim':say(e,'我是预言家。')
    if variant=='retraction':say(a,'我撤回预言家身份。')
    say(b,f'我今天投{me}。')
    if variant=='candidate_mismatch':say(c,f'我今天投{d}。')
    elif variant=='quote_only':say(c,f'{b}说：“我今天投{me}。”')
    else:say(c,f'我今天投{me}。')
    if variant=='withdraw_vote':say(c,'我撤回主票。')
    for s,t in ((me,b),(a,b),(b,me),(c,me),(d,b),(e,d if variant=='split' else b)):
        if variant=='missing_ballot' and s==e:continue
        notice('vote',s,t)
    if variant=='conflicting_ballot':notice('vote',e,d)
    notice('vote_result',b if variant!='conflicting_result' else d,
           f'{b if variant!="conflicting_result" else d}被投票出局')
    if variant=='late_report':say(a,report)
    notice('night',day=2)
    if variant=='future_event':say(d,'我会再听发言。',2)
 msg='未提供刀口，解药不可用，毒药可用。'
 for shift in range(6):
    me,a,b,c,d,e=[f'{(n+shift)%6+1}号' for n in range(6)]
    if case=='use':
        setup();assert act(msg)=='毒'+c
        assert act(msg)=='毒'+c and not calls
        assert obj._medicine_status['poison']=='reserved'
        notice('skill_result',text='女巫毒了【'+c+'】',day=2)
        assert obj._medicine_status['poison']=='confirmed'
        assert obj._skill_decisions['round:2']['receipt']=='effect_confirmed'
        assert obj._confirmed_rescues=={a}
        assert act(msg)=='毒'+c
        notice('night_info',text=f'昨晚{c}出局',day=2)
        assert act(msg,3)=='不使用'
    elif case=='boundaries':
        for v in ('rescue_candidate','other_rescue','missing_receipt','missing_dawn',
                  'third_claim','retraction','candidate_mismatch','quote_only','withdraw_vote',
                  'split','missing_ballot','conflicting_ballot','late_report','future_event'):
            setup(v);out=act(msg);assert out=='不使用',(v,out)
        # This inconsistent host outcome leaves the earlier black alive.
        # R14 already poisons that black; R15 must not apply its new co-vote branch.
        setup('conflicting_result');assert act(msg)=='毒'+b
        setup();assert act('未提供刀口，解药不可用，毒药不可用。')=='不使用'
        setup();assert act('今晚'+c+'被杀，解药不可用，毒药可用。')=='不使用'
        assert not calls
    elif case=='off':
        setup();os.environ['WITCH_STRATEGIC_MEDICINE']='off';assert act(msg)=='不使用'
        os.environ['WITCH_STRATEGIC_MEDICINE']='on';assert act(msg)=='不使用' # cached action must remain
        setup();assert act(msg)=='毒'+c
        reset();assert obj._confirmed_rescues==set() and obj._medicine_status['poison']=='available'
    elif case=='receipt':
        # Keep old high-evidence poison behavior, independently test protocol.
        reset();assert act(f'今晚{d}被杀，解药可用，毒药可用。',1)=='救'+d
        notice('skill_result',text='女巫救了'+d);notice('night_info',text='平安夜')
        say(a,f'我是预言家。昨晚查验{me}是狼人。');notice('vote_result',text='平票，无人出局');notice('night',day=2)
        os.environ['WITCH_STRATEGIC_MEDICINE']='off'
        assert act(msg)=='毒'+a
        for text in ('女巫毒了'+b,'女巫未成功毒了'+a,'', '毒药使用失败'):
            notice('skill_result',text=text,day=2);assert obj._medicine_status['poison']=='reserved',text
        notice('skill_result',text='女巫毒了'+a,day=2)
        assert obj._medicine_status['poison']=='confirmed' and obj._confirmed_rescues=={d}
        notice('night_info',text=f'昨晚{a}出局',day=2);notice('vote_result',text='平票，无人出局',day=2)
        assert act(msg,3)=='不使用' and not calls
        os.environ['WITCH_STRATEGIC_MEDICINE']='on'
    else:raise AssertionError(case)
print('STRATEGIC MEDICINE PASS',case)
'''

class TestStrategicMedicine(unittest.TestCase):
    def run_case(self,case):
        env=dict(os.environ,PYTHONPATH=str(ROOT/'werewolf'),MODEL_NAME='offline-medicine',
                 API_KEY='offline-test',BASE_URL='http://127.0.0.1:1',WEREWOLF_IFLOW_TRANSPORT_MODE='off',
                 WEREWOLF_CORE_SHADOW='off',WEREWOLF_SHARED_INTEL='1',WEREWOLF_BAYES_MODE='on',
                 WEREWOLF_CSP_MODE='on',GOOD_TEAM_COORDINATION='on',DIAG_STATIC_ACTIONS='0',
                 WITCH_STRATEGIC_MEDICINE='on')
        p=subprocess.run([sys.executable,'-c',SCRIPT,case],env=env,cwd=ROOT,capture_output=True,
                         encoding='utf-8',timeout=120)
        self.assertEqual(p.returncode,0,p.stdout+p.stderr)
        self.assertIn('STRATEGIC MEDICINE PASS '+case,p.stdout)
    def test_second_night_strict_closed_ballot(self):self.run_case('use')
    def test_weak_or_inconsistent_evidence_preserves_old_action(self):self.run_case('boundaries')
    def test_switch_and_night_idempotence(self):self.run_case('off')
    def test_actual_poison_receipt_and_inventory(self):self.run_case('receipt')
    def test_all_normal_first_day_ballot_profiles(self):
        from itertools import product
        from witch.medicine import Night,choose
        from shared_strategy import SEATS
        for shift in range(6):
            me,a,b,c,d,e=[SEATS[(i+shift)%6] for i in range(6)]
            legal=[tuple(t for t in SEATS if t!=s) for s in SEATS]
            positives=0
            for votes in product(*legal):
                ballot=dict(zip(SEATS,votes))
                night=Night(me,2,frozenset(SEATS)-{b},(1,2),tuple(ballot.items()),
                            ((a,((b,'狼人'),)),),(a,),((c,me),))
                # Independent reference: only the exact required assignments.
                expected=all(ballot[s]==b for s in (me,a,d,e)) and all(ballot[s]==me for s in (b,c))
                result=choose(night,'不使用',{'poison'},None,{c:0.0},confirmed_rescues={a})
                self.assertEqual(result is not None,expected,(shift,ballot,result))
                if result:
                    self.assertEqual(result[0],'毒'+c);positives+=1
            self.assertEqual(positives,1)
