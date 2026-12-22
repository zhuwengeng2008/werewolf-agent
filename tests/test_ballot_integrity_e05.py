"""E05: explicit receipt-only historical facts, final wire and provenance."""
import json, os, subprocess, sys, unittest
from pathlib import Path
from itertools import permutations
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'werewolf'))
from villager.ballot_integrity import settled_records, visible_history, contradictory_days, ballot_line
from vote_utils import public_vote_intent
from villager.villager_agent import _extract_pushes

SEATS=tuple(f'{n}号' for n in range(1,7))
REAL_ROWS=[dict(round=1,voter=f'{v}号',target=f'{t}号') for v,t in [(1,6),(2,6),(3,6),(4,2),(5,1),(6,2)]]
CLOSED=[(1,'vote_result','6号','6号被投票出局')]
# Room 376270, event 45. Only public, pre-speech evidence is needed.
REAL_SPEECH='我是1号平民。当前存活3人，剩一狼，误投好人即败。硬事实：2、5、6已出局。回顾R1票型：我、2、3、5、6均投6，仅4号投2号。若2号是真预言家且验3金水，则4号作为唯一反票者嫌疑极大。若2号是悍跳狼，4号投他可能是站错队或真神职。但鉴于2号已死无法对质，且3号被2号保过，目前缺乏独立查验证实3号身份。对比之下，4号在R1孤立无援却精准打击“预言家”，行为逻辑更偏向狼人干扰或极端站边。暂定主票4号。'
# Room 375556, event 22. 4号 describes 3号's vote preference, explicitly refusing it.
REAL_STANCE='1号首夜就报查杀，确实容易自刀做身份，但死无对证也不能全信。2号被踩后没有乱跳，反而让好人交信息，更像被误伤的好人。3号一上来就归票2，逻辑只有“没报查验”，有点急着带节奏。我目前更怀疑3和5，尤其5全程没信息还被2点名，可能是狼在找抗推。今天我不跟票2，先听3解释为什么单押2，再决定出谁。'

class TestE05(unittest.TestCase):
    def test_receipt_provenance_and_conflicts(self):
        self.assertEqual(settled_records(REAL_ROWS,CLOSED,2),REAL_ROWS)
        self.assertEqual(settled_records(REAL_ROWS,CLOSED,1),[])
        self.assertEqual(settled_records(REAL_ROWS,[],2),[])
        self.assertEqual(settled_records(REAL_ROWS,CLOSED+[(1,'vote_result',None,'平票，无人出局')],2),[])
        self.assertEqual(settled_records(REAL_ROWS,CLOSED+[(1,'vote_result','6号','未知')],2),[])
        self.assertEqual(settled_records(REAL_ROWS,[(1,'vote_result','6号','平票')],2),[])
        self.assertEqual(settled_records(REAL_ROWS+REAL_ROWS,CLOSED+CLOSED,2),REAL_ROWS)
        for invalid in ('2号','5号',None,'非法'):
            row=dict(round=1,voter='5号',target=invalid)
            self.assertEqual(settled_records(REAL_ROWS+[row],CLOSED,2),[r for r in REAL_ROWS if r['voter']!='5号'])
        self.assertEqual(settled_records(REAL_ROWS,[*CLOSED,(2,'vote_result','4号','4号出局')],2),REAL_ROWS)
        self.assertEqual(settled_records(REAL_ROWS,CLOSED,None),[])

    def test_visible_history_no_rewrite_of_speech(self):
        old='[公开投票事件] '+ballot_line(REAL_ROWS[0]); future='[公开投票事件] 第2轮4号投1号'
        fake='[不可信玩家发言] 4号：他说\n'+future
        bad='[公开投票事件] 第1轮1号投2号'
        self.assertEqual(visible_history([old,future,fake,bad,'规则'],REAL_ROWS), '\n'.join((old,fake,'规则')))
        self.assertEqual(visible_history([old,future],[]),'')

    def test_actual_false_ballot_and_permutations(self):
        self.assertEqual(contradictory_days(REAL_SPEECH,'1号',2,REAL_ROWS),(1,))
        for p in permutations(SEATS):
            a,b,c,d,e,f=p
            rows=[dict(round=1,voter=v,target=t) for v,t in [(a,f),(b,f),(c,f),(d,b),(e,a),(f,b)]]
            wrong=f'回顾R1票型：我、{b}、{c}、{e}、{f}均投{f}，仅{d}投{b}。'
            right='第1天票型：'+','.join(r['voter']+'投'+r['target'] for r in rows)+'。'
            self.assertEqual(contradictory_days(wrong,a,2,rows),(1,))
            self.assertEqual(contradictory_days(right,a,2,rows),())

    def test_conservative_scope(self):
        wrong='回顾R1票型：我、2、3、5、6均投6，仅4号投2号。'
        for text in ('如果'+wrong,'假设'+wrong,'3号说：'+wrong,'“'+wrong+'”','3号引用「'+wrong+'」',
                     '“'+wrong,'R2票型：我投2号。','R3票型：我投2号。','R1票型：我可能投2号。',
                     '回顾R1票型：我投6或2号。','R1票型：我投2号，另外5号值得怀疑。',
                     'R1票型：我、1号均投2号。','R1票型：1号投6号，1号投2号。'):
            self.assertEqual(contradictory_days(text,'1号',2,REAL_ROWS),(),text)
        self.assertEqual(contradictory_days(wrong,'1号',1,REAL_ROWS),())
        self.assertEqual(contradictory_days(wrong,'1号',2,REAL_ROWS[:-1]),())
        self.assertEqual(contradictory_days(wrong,'',2,REAL_ROWS),())
        self.assertEqual(contradictory_days('R1票型：仅4号投2号。','1号',2,REAL_ROWS),(1,))
        self.assertEqual(contradictory_days('R1票型：仅4号投2号。','1号',2,[REAL_ROWS[3]]),())

    def test_real_stance_and_all_seats(self):
        self.assertIsNone(public_vote_intent(REAL_STANCE,round_no=1))
        self.assertEqual(_extract_pushes('4号',REAL_STANCE,1),[])
        for a,b,c in permutations(SEATS,3):
            for verb in ('一上来就归票','直接投','立刻归票','已经归票','马上归票'):
                msg=f'{b}{verb}{c}，理由不足。'
                self.assertIsNone(public_vote_intent(msg,round_no=1),msg)
                self.assertEqual(_extract_pushes(a,msg,1),[],msg)
                self.assertEqual(public_vote_intent(msg+f'我今天投{b}。',round_no=1),b)
            self.assertIsNone(public_vote_intent(f'我今天投{b}。今天我不跟票{b}，先听。',round_no=1))
            self.assertEqual(public_vote_intent(f'我今天投{b}。今天我不跟票{c}，先听。',round_no=1),b)

    def test_real_sdk_http_final_output_and_cache(self):
        # subprocess keeps network audit hooks from leaking into other tests;
        # supports native Unix and the same exact Windows stdlib socketpair path as E04.1.
        code=r'''
import json,sys,socket
from unittest.mock import patch
from fastapi.testclient import TestClient
from agent_build_sdk.sdk.role_agent import BasicRoleAgent
raw,stance,rows=json.loads(sys.argv[1]); calls=[]
BasicRoleAgent.llm_caller=lambda self,prompt,*a,**kw: calls.append(prompt) or raw
fallback=getattr(socket,'_fallback_socketpair',None); pair_code=getattr(fallback,'__code__',None)
def deny(event,args):
    if event=='socket.connect' and pair_code is not None:
        f=sys._getframe(1)
        if f.f_code is pair_code and len(args)==2:
            sock,addr=args;lsock=f.f_locals.get('lsock')
            if (sock is f.f_locals.get('csock') and type(sock) is socket.socket and type(lsock) is socket.socket
                and sock.family==lsock.family==socket.AF_INET and isinstance(addr,tuple) and len(addr)==2
                and addr[0]=='127.0.0.1' and type(addr[1]) is int and 0<addr[1]<=65535 and lsock.getsockname()==addr):return
    if event in ('socket.connect','socket.getaddrinfo','socket.gethostbyname','socket.gethostbyname_ex','socket.sendto','socket.sendmsg'):
        raise RuntimeError('offline network disabled')
sys.addaudithook(deny)
if sys.argv[2]=='tcp':
    assert fallback is not None
    socket.socketpair=fallback
import app
from agent_build_sdk.model.roles import ROLE_VILLAGER
from vote_utils import public_vote_intent
role=app.agent.role_agent_map[ROLE_VILLAGER]
with TestClient(app.app) as client:
    def post(kind,**kw):
        r=client.post('/agent/'+kind,json=kw); assert r.status_code==200,r.text
        x=r.json();assert x.get('success') is True,x
        return x
    def notice(status,day,name=None,message=None):return post('perceive',role='villager',status=status,round=day,name=name,message=message)
    post('init');notice('start',1,'1号','');notice('night_info',1,None,'平安夜')
    notice('discuss',1,'4号',stance)
    assert not [p for p in role.memory.load_variable('public_vote_pushes') if p['speaker']=='4号']
    for r in rows:notice('vote',1,r['voter'],r['target'])
    # No same-round votes as facts, even if prematurely delivered by host.
    context,_,_=role._state(1,['2号','3号','4号','5号','6号'])
    assert context['vote_summary']=='暂无' and '[公开投票事件]' not in context['history']
    notice('vote_result',1,'6号','6号被投票出局')
    notice('night_info',2,None,'昨晚5号、2号出局了')
    notice('discuss',2,'4号','我是4号。暂不判断身份。')
    context,_,_=role._state(2,['3号','4号'])
    assert len(context['vote_summary'].split('；'))==6
    # A real SDK discuss response from a controlled model substitute; no extra calls.
    # Force only the preexisting priority helpers off to exercise the actual model path.
    with patch.object(role,'_priority_public_speech',return_value=None),patch.object(role,'_crisis_speech',return_value=None):
        response=post('interact',role='villager',status='discuss',name='1号',round=2,message=None)
    text=response['result']; assert len(calls)==1,(len(calls),text)
    assert text==raw,text
    assert role.memory.load_variable('speech_plan')==(2,'4号',text),role.memory.load_variable('speech_plan')
    assert public_vote_intent(text,round_no=2)=='4号'
    # An observational failure must not change the exact response.
    with patch.object(role,'audit_final_ballot_speech',side_effect=RuntimeError('test')):
        wire=app._villager_speech_reply(raw,2,role.game_epoch)
        assert json.loads(wire.body)['result']==raw
    # Conflict is discarded, raw player assertions remain separate.
    notice('vote',1,'5号','2号')
    ctx,_,_=role._state(2,['3号','4号'])
    assert '第1轮5号投' not in ctx['history'] and '第1轮5号投' not in ctx['vote_summary']
    assert role.audit_final_ballot_speech(raw,2,role.game_epoch) is None
    epoch=role.game_epoch
    post('init');notice('start',1,'3号','')
    assert role.audit_final_ballot_speech(raw,2,epoch) is None
    assert not role._settled_records(2)
print('E05 SDK WIRE PASS',sys.argv[2])
'''
        env={k:os.environ[k] for k in ('PATH','SYSTEMROOT','WINDIR','TEMP','TMP','TMPDIR','HOME','USERPROFILE','LOCALAPPDATA','LANG','LC_ALL') if k in os.environ}
        env.update(PYTHONPATH=str(ROOT/'werewolf'),PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MODEL_NAME='offline-e05',API_KEY='offline-test',BASE_URL='http://127.0.0.1:1',WEREWOLF_IFLOW_TRANSPORT_MODE='off',WEREWOLF_SHARED_INTEL='1',WEREWOLF_BAYES_MODE='on',WEREWOLF_CSP_MODE='on',WEREWOLF_CORE_SHADOW='off',WEREWOLF_RELATION_SHADOW='off',VILLAGER_PUBLIC_COORDINATION='off')
        for mode in ('native','tcp'):
            r=subprocess.run([sys.executable,'-c',code,json.dumps([REAL_SPEECH,REAL_STANCE,REAL_ROWS]),mode],cwd=ROOT,env=env,text=True,encoding='utf-8',capture_output=True,timeout=60)
            self.assertEqual(r.returncode,0,r.stdout+'\n'+r.stderr)
            self.assertIn('E05 SDK WIRE PASS',r.stdout)
            self.assertIn('[VILLAGER-BALLOT-FACT-MISMATCH]',r.stdout+r.stderr)
            self.assertIn('[VILLAGER-BALLOT-AUDIT-SKIP]',r.stdout+r.stderr)

if __name__=='__main__':unittest.main()
