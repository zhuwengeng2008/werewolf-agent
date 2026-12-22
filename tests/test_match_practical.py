"""Actual SDK/ASGI competition regressions; fake models, no network."""
import os
from pathlib import Path
import subprocess
import sys
import unittest
ROOT=Path(__file__).resolve().parents[1]
SCRIPT=r'''
import sys
from fastapi.testclient import TestClient
import app
from vote_utils import public_vote_intent
from public_evidence import _extract_seer_claims, _is_self_seer
from wolf.wolf_agent import _NEUTRAL_SPEECH
case=sys.argv[1]
role='villager' if case in ('opening','false_seer','last_words','save_clue') else 'wolf'
obj=app.agent.role_agent_map[role]; reply=''; calls=[]
def model(prompt):
    calls.append(prompt); return reply
obj.llm_caller=model; app._install_llm_probe(obj,role)
with TestClient(app.app) as client:
    def post(route,status=None,name=None,message=None,day=1):
        r=client.post('/agent/'+route,json=dict(role=role,status=status,name=name,message=message,round=day))
        assert r.status_code==200 and r.json()['success'],r.text
        return r.json().get('result')
    def notice(name,text,day=1): return post('perceive','discuss',name,text,day)
    def reset(me_,mate=None):
        global me
        me=me_; calls.clear(); assert client.post('/agent/init').json()['success']
        post('perceive','start',me,'你的队友是'+mate if mate else None)
        post('perceive','night')
        if role=='wolf':
            post('perceive','wolf_speech',mate,'今晚刀3号。NIGHT_SECRET_CANARY')
            post('perceive','skill_result',message='RECEIPT_SECRET_CANARY')
        post('perceive','night_info',message='平安夜')
    def act(status='discuss',message=None,day=1): return post('interact',status,me,message,day)
    for shift in range(6):
        me_,a,b,c,d,e=[f'{(i+shift)%6+1}号' for i in range(6)]; choices=[a,b,c,d,e]
        if case=='opening':
            for prior in (None,f'我是{a}平民。平安夜可能有人获救，大家先不要乱投。',f'我是{a}平民。我今天投{me_}。'):
                reset(me_)
                if prior: notice(a,prior)
                reply=f'我是{me_}平民。暂定主票：{b}。备选怀疑对象{c}。'
                text=act(); assert public_vote_intent(text) is None and not calls,text
                assert '主票：' not in text and b not in text and c not in text,text
                assert obj._speech_plan(1,choices)[0] is None
            reset(me_); notice(a,f'我是预言家，昨晚查验{b}是狼人。今天建议集中票{b}。')
            text=act(); assert a in text and b in text,text
        elif case=='false_seer':
            reset(me_); notice(a,f'我是预言家，昨晚查验{me_}是狼人。今天建议集中票{me_}。')
            reply=b; text=act(); assert a in text and me_ in text and '查验' in text,text
            assert public_vote_intent(text)==a,text
            assert act('vote',','.join(choices))==a and not calls
            reset(me_); notice(a,f'我是预言家。昨晚查验{b}是狼人。昨晚查验{c}是好人。今天建议投{b}。')
            _,ev,_=obj._state(1,choices); assert a in ev['contradictions'] and ev['lone_plausible_seer'] is None,ev
            reset(me_); notice(a,f'我是预言家。昨晚查验{b}是狼人。'); notice(a,f'昨晚查验{c}是好人。',2)
            assert a not in obj._state(2,choices)[1]['contradictions']
            for bad,day in [(f'{b}说“我是预言家，昨晚验{me_}是狼人。”',1),(f'如果我是预言家，我会查验{me_}。',1),(f'我是预言家，昨晚查验{me_}是狼人。',2)]:
                reset(me_); notice(a,bad,day); assert not obj._state(1,choices)[1].get('self_false_claimants'),bad
            reset(me_); notice(a,f'我是预言家，昨晚查验{me_}是狼人。'); notice(a,'我撤回预言家身份。')
            assert not obj._state(1,choices)[1].get('self_false_claimants')
            reset(me_); notice(a,f'我是预言家，昨晚查验{me_}是狼人。'); notice(c,f'我是预言家，昨晚查验{b}是狼人。')
            assert not obj._state(1,choices)[1]['self_false_target']
            reset(me_); notice(a,f'我是预言家，昨晚查验{b}是狼人。今天建议集中票{b}。'); reply=c
            text=act(); assert public_vote_intent(text) is None and not calls,text
            reset(me_); notice(a,f'我是预言家，昨晚验{b}是狼人。今天建议集中票{b}。'); reply=c
            assert act('vote',','.join(choices))==c and len(calls)==1
            reset(me_); notice(a,f'我是预言家，昨晚验{b}是狼人。今天建议集中票{b}。')
            for other in (b,c,d,e): notice(other,'我是平民，先核对查验。')
            assert act('vote',','.join(choices))==b and not calls
        elif case=='save_clue':
            def setup(first,witch,extra=None,peace=True):
                reset(me_)
                if not peace: post('perceive','night_info',message='昨晚'+e+'出局')
                if extra: notice(e,extra)
                notice(a,first); notice(b,witch)
                notice(c,f'我是预言家。昨晚查验{d}是狼人。今天建议集中票{d}。')
                obj.memory.set_variable('vote_round',1)
                return obj._state(1,choices)[1]
            first=f'我是平民，平安夜说明{me_}大概率被女巫保了，或者狼刀空了。'
            witch=f'我是女巫。昨晚我救的是{me_}。'
            ev=setup(first,witch); assert ev['early_save_clue']==(a,me_,b),ev
            reply=None; assert act('vote',','.join(choices))==a and len(calls)==1
            ev=setup(first,witch); reply=d; assert act('vote',','.join(choices))==d
            for x,y,z,peace in [(f'如果平安夜说明{me_}被女巫救了。',witch,None,True),
                                (f'{b}说“平安夜说明{me_}被女巫救了。”',witch,None,True),
                                (first,f'我是女巫。昨晚我救的是{d}。',None,True),
                                (first,f'我是女巫。如果昨晚我救的是{me_}。',None,True),
                                (first,f'昨晚我救的是{me_}。',None,True),
                                (first,witch,'之前我已经说过夜间消息。',True),
                                (first,witch,None,False)]:
                assert not setup(x,y,z,peace)['early_save_clue'],(x,y,z,peace)
            ev=setup(first,witch); notice(d,f'我是女巫。昨晚我救的是{me_}。')
            assert not obj._state(1,choices)[1]['early_save_clue']
        elif case=='last_words':
            reset(me_); notice(a,f'我是预言家。昨晚查验{b}是好人。今天建议投{me_}。')
            for v,t in zip([a,b,c,d,e,me],[me]*5+[c]): post('perceive','vote',v,t)
            post('perceive','vote_result',me,f'{me}被投票出局'); reply=f'{a}查杀了{b}。我今天投{a}。'
            text=act(message='你已经出局，请发表最后的遗言')
            assert not calls and f'{b}为好人' in text and f'{b}为狼人' not in text,text
            assert public_vote_intent(text) is None and len(text)<=210,text
        elif case=='privacy':
            reset(me_,a); notice(b,'公开记录PUBLIC_CANARY。我是普通平民。'); reply='我是普通平民，我会核对发言和票型。'
            assert act()==reply and 'PUBLIC_CANARY' in calls[-1]
            for forbidden in ('NIGHT_SECRET_CANARY','RECEIPT_SECRET_CANARY','真实身份是狼人','身份狼人','狼人队友','【你的角色】'):
                assert forbidden not in calls[-1],(forbidden,calls[-1])
            for leak in (f'我是{me_}狼人。',f'我是{me_}，狼人。',f'本人是{me_}狼人。',f'我和{a}都是狼。','作为狼人，我认为应该集中投票。','我的底牌是狼。','我就是狼。','我其实就是狼人。','我是这局的狼。','我们狼队应该统一票型。',f'我是真狼，{a}和我一伙。','我\u200b是\u200b狼人。',f'**我是{me_}狼人**。',f'我是预言家。昨晚验{b}是狼人。',f'我们昨晚刀的是{b}。'):
                reset(me_,a); reply=leak; assert act()==_NEUTRAL_SPEECH,leak
            for safe in (f'我不是狼人。{b}的发言还需核对。',f'{b}像狼人，但不是查杀。',f'{b}公开称{c}是狼人，我先核对原话。','昨晚平安夜可能是女巫用了药。'):
                reset(me_,a); reply=safe; assert act()==safe,safe
            reset(me_,a); reply=b; assert act('vote',','.join(choices))==b
            assert 'NIGHT_SECRET_CANARY' in calls[-1] and 'RECEIPT_SECRET_CANARY' in calls[-1]
        elif case=='bluff':
            reset(me_,a); notice(c,f'我今天投{b}。'); reply='正常平民发言。'; speech=act()
            assert _is_self_seer(speech,me),speech
            assert _extract_seer_claims(me,speech,1)[0]['target']==b,speech
            assert public_vote_intent(speech)==b and not calls,speech
            assert act()==speech; notice(me,speech); assert act()==speech
            assert act('vote',','.join(choices))==b and not calls
            for earlier in (f'我是预言家，昨晚验{d}是好人。',f'我今天投{a}。','我暂不定票。'):
                reset(me_,a); notice(c,earlier); reply='普通平民，我先核对原话。'; assert act()==reply and len(calls)==1,earlier
            reset(me_,a); notice(a,f'我是预言家。昨晚查验{d}是狼人。'); notice(c,f'我今天投{b}。'); assert act()==reply and len(calls)==1
            reset(me_,a); notice(c,f'我是预言家，昨晚验{d}是好人。'); notice(c,'我撤回预言家身份。'); notice(e,f'我今天投{b}。'); assert act()==reply and len(calls)==1
            reset(me_,a); assert act()==reply; notice(c,f'我今天投{b}。'); assert not _is_self_seer(act(),me)
            reset(me_,a); notice(c,f'我今天投{b}。'); post('perceive','vote_result',me,f'{me}出局'); assert not _is_self_seer(act(message='你已经出局，请发表最后的遗言'),me)
        else: raise AssertionError(case)
print('PRACTICAL PASS',case)
'''
class TestMatchPractical(unittest.TestCase):
    def run_case(self,case):
        env=dict(os.environ,PYTHONPATH=str(ROOT/'werewolf'),MODEL_NAME='offline-practical',API_KEY='offline-test',BASE_URL='http://127.0.0.1:1',WEREWOLF_IFLOW_TRANSPORT_MODE='off',WEREWOLF_SHARED_INTEL='1',WEREWOLF_BAYES_MODE='on',WEREWOLF_CSP_MODE='on',WEREWOLF_CORE_SHADOW='off',DIAG_STATIC_ACTIONS='0',VILLAGER_OPENING_DISCIPLINE='on',WOLF_FAKE_SEER_MODE='opportunistic' if case=='bluff' else 'off')
        p=subprocess.run([sys.executable,'-c',SCRIPT,case],env=env,cwd=ROOT,capture_output=True,encoding='utf-8',timeout=60)
        self.assertEqual(p.returncode,0,p.stdout+p.stderr); self.assertIn('PRACTICAL PASS '+case,p.stdout)
    def test_opening(self): self.run_case('opening')
    def test_false_seer(self): self.run_case('false_seer')
    def test_save_clue(self): self.run_case('save_clue')
    def test_last_words(self): self.run_case('last_words')
    def test_privacy(self): self.run_case('privacy')
    def test_bluff(self): self.run_case('bluff')
