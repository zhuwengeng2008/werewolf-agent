"""Public claim conflict and conditional own plan: real SDK, local model fixture."""
import os
import subprocess
import sys
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
# Own emitted text only. No post-game identities used as input.
WITCH_TEXT = ('我是1号。昨晚平安夜，2号首发言无逻辑同时点我和3号，这种撒网式踩人很像狼队找抗推位或试探好人反应，嫌疑最大。'
              '3号虽自报平民且回应了质疑，但6号指出其拉票太顺，这点需保留观察。目前场上无人明确报查验，信息极少。'
              '鉴于2号开局就攻击我，且缺乏具体依据，我倾向于认为2号在带节奏。建议今天重点听4号和预言家（若有）的发言，'
              '若无人跳预，我会优先出2号以正视听，避免被狼队控场。')
SCRIPT = r'''
import sys
from fastapi.testclient import TestClient
import app
case = sys.argv[1]
with TestClient(app.app) as client:
    def start(role, me):
        assert client.post('/agent/init').json()['success']
        post(role,'start',me)
    def post(role,status,name=None,message=None,day=1,route='perceive'):
        rr=client.post('/agent/'+route,json=dict(role=role,status=status,name=name,message=message,round=day))
        assert rr.status_code==200 and rr.json()['success'],rr.text
        return rr.json().get('result')
    for shift in range(6):
        a,b,c,me,other,last=[str((n+shift)%6+1)+'号' for n in range(6)]
        legal=[a,b,c,other,last]
        if case=='villager':
            role='villager'; start(role,me); r=app.agent.role_agent_map[role]
            post(role,'discuss',a,f'我是预言家，昨晚查验{c}是狼人。今天归票{c}。')
            post(role,'discuss',b,f'我是预言家，昨晚查验{c}是好人。')
            before=r._state(1,legal)[1]['risk_scores'][a]
            post(role,'discuss',c,f'我是女巫。今天建议集中票{a}，避免平票。')
            evidence=r._state(1,legal)[1]
            assert a in evidence.get('contested_role_reciprocal_push',set()),evidence
            assert evidence['risk_scores'][a]>before,evidence
            assert r.suggest_vote_fallback(legal,1)==a,(shift,evidence)
            _, ev, pushes=r._state(1,legal)
            assert r._decide_vote(other,legal,ev,pushes,me)[0]==other
            post(role,'discuss',c,f'我不建议集中票{a}。')
            assert not r._state(1,legal)[1]['contested_role_reciprocal_push']
            post(role,'discuss',c,'我撤回之前的主票。')
            assert not any(p['speaker']==c and p['round']==1 for p in r._state(1,legal)[2])
            assert r._state(2,legal)[1]['risk_scores'][a]==0
            start(role,me)
            post(role,'discuss',a,f'我是预言家，昨晚查验{c}是狼人。今天归票{c}。')
            post(role,'discuss',b,f'我是预言家，昨晚查验{c}是好人。')
            post(role,'discuss',c,f'今天建议集中票{a}。')
            post(role,'discuss',c,'我是女巫。',day=2)
            assert not r._state(1,legal)[1]['contested_role_reciprocal_push']
        else:
            role='witch'; start(role,me); r=app.agent.role_agent_map[role]
            speech=f'目前无人明确报验。若无人跳预，我会优先出{a}，避免分票。'
            r.llm_caller=lambda _:speech
            assert post(role,'discuss',me,route='interact')==speech
            assert r._speech_plans[1]['target'] is None
            assert r._score_targets(legal,1,'vote')[0][a]>0
            assert r.suggest_vote_fallback(legal,1)==a
            assert r._score_targets(legal,1,'poison')[0][a]==0
            assert r._score_targets(legal,2,'vote')[0][a]==0
            post(role,'discuss',b,f'我是预言家，昨晚查验{other}是狼人。今天投{other}。')
            assert r.suggest_vote_fallback(legal,1)==other
            assert not any('conditional' in reason for reason in r._score_targets(legal,1,'vote')[1][a])
            start(role,me); assert not r._speech_plans
    if case=='witch':
        start('witch','1号'); r=app.agent.role_agent_map['witch']; text=sys.argv[2]
        r.llm_caller=lambda _:text
        assert post('witch','discuss','1号',route='interact')==text
        assert r.suggest_vote_fallback(['2号','3号','4号','5号','6号'],1)=='2号'
print('PASS rotated '+case)
'''

class TestPublicConflict(unittest.TestCase):
    def test_commitment_forms(self):
        sys.path.insert(0, str(ROOT/'werewolf'))
        from vote_utils import public_vote_intent
        for n in range(1,7):
            target=f'{n}号'
            self.assertEqual(public_vote_intent(f'今天建议集中票{target}，避免平票。'),target)
            self.assertEqual(public_vote_intent(f'我倾向今天出{target}，请解释。'),target)
            for text in (f'我不建议集中票{target}。',f'如果没有查杀，建议集中票{target}。',
                         f'2号声称今天建议集中票{target}。',f'建议集中票{target}或1号。'):
                self.assertIsNone(public_vote_intent(text),text)
    def test_conditional_guard(self):
        self.run_script(r'''from witch.witch_agent import _conditional_no_seer_vote as f
for n in range(1,7):
 t=f'{n}号'
 assert f(f'若无人跳预，我会优先出{t}。')==t
 for s in (f'3号说若无人跳预，我会优先出{t}。',f'“若无人跳预，我会优先出{t}。”',f'若无人跳预，我不会出{t}。',f'若无人跳预，我会优先出{t}或2号。',f'若无人跳预，我会优先出{t}。我撤回主票。',f'若无人跳预，我会优先出{t}。如果有人跳预，我会出3号。',f'若无人跳预，我会优先出{t}？',f'若无人跳预，我会优先出{t}。现在不投{t}。',f'如果我活着，若无人跳预，我会优先出{t}。'):
  assert f(s) is None,s
''')
    def run_script(self,script,*args,mode='off'):
        env=dict(os.environ,PYTHONPATH=str(ROOT/'werewolf'),MODEL_NAME='offline-conflict',API_KEY='offline-test',BASE_URL='http://127.0.0.1:1',WEREWOLF_CORE_SHADOW=mode,WEREWOLF_IFLOW_TRANSPORT_MODE='off',WEREWOLF_BAYES_MODE='off',WEREWOLF_CSP_MODE='off',DIAG_STATIC_ACTIONS='0')
        p=subprocess.run([sys.executable,'-c',script,*args],cwd=ROOT,env=env,capture_output=True,encoding='utf-8',timeout=40)
        self.assertEqual(p.returncode,0,p.stdout+p.stderr)
    def test_villager_off(self): self.run_script(SCRIPT,'villager')
    def test_villager_shadow(self): self.run_script(SCRIPT,'villager',mode='shadow')
    def test_witch_off(self): self.run_script(SCRIPT,'witch',WITCH_TEXT)
    def test_witch_shadow(self): self.run_script(SCRIPT,'witch',WITCH_TEXT,mode='shadow')
