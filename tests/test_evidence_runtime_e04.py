"""E04: bounded public report attribution and lossless observational logging."""
import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'werewolf'))
from public_evidence import _extract_seer_claims
from shared_strategy import SEATS, SharedStrategy
from canonical_evidence import collect


def checks(speaker, text, previous=False):
    return {(x['target'], x['verdict']) for x in _extract_seer_claims(
        speaker, text, 1, previously_claimed=previous)}


class TestE04(unittest.TestCase):
    def test_explicit_named_short_third_party_report(self):
        for i in range(6):
            a,b,c,d,e,f = SEATS[i:] + SEATS[:i]
            for report in (f'{b}对跳预言家并查杀{c}', f'{b}果然查杀{c}',
                           f'{b}昨晚报了金水{c}', f'但{b}再次查杀{c}',
                           f'{b}查杀{c}', f'{b}的查杀{c}'):
                with self.subTest(speaker=a, report=report):
                    self.assertEqual(checks(a, f'我是预言家。昨夜查验{d}是狼人。{report}。'), {(d, '狼人')})
                    self.assertEqual(checks(a, report, True), set())
                    self.assertEqual(checks(a, f'我是预言家，{report}，我查杀{d}。'), {(d, '狼人')})

    def test_no_loss_of_genuine_reports(self):
        for i in range(6):
            a,b,c,d,e,f = SEATS[i:] + SEATS[:i]
            for report, expected in ((f'我是预言家。查杀{c}。', {(c,'狼人')}),
                (f'我是{a}预言家。{a}果然查杀{c}。', {(c,'狼人')}),
                (f'我是预言家。{c}是我的金水。', {(c,'好人')}),
                (f'我是预言家。{b}查杀{c}，我查杀{d}。', {(d,'狼人')}),
                (f'我是预言家。{b}查杀{c}。昨晚查验{d}是好人。', {(d,'好人')}),
                (f'我是预言家。{b}说：查杀{c}。我查杀{d}。', {(d,'狼人')}),
                (f'我是预言家。{b}果然查杀{c}。我退水。', set())):
                self.assertEqual(checks(a, report), expected, (a,report))
            self.assertEqual(checks(a, f'昨晚查验{d}是好人。', True), {(d,'好人')})

    def test_real_log_and_canonical_receipt_separation(self):
        speech='我是3号预言家，昨夜查验2号是狼人。6号对跳预言家并查杀5号，明显与我的查验冲突；5号发言谨慎，更像平民，6号疑似狼队友。今天请大家优先出2号，若2号被保，则重点怀疑6号。请女巫不要乱救毒，村民跟票。'
        self.assertEqual(checks('3号',speech), {('2号','狼人')})
        store=SharedStrategy()
        store.ingest('villager','start','5号')
        store.ingest('villager','night_info',None,'平安夜',1)
        store.ingest('villager','discuss','6号','我是预言家，查杀5号。',1)
        store.ingest('villager','discuss','3号',speech,1)
        snap=store.freeze_vote('villager',1)
        self.assertIn(speech, [e.text for e in snap.events])
        e=collect(snap)
        self.assertEqual({(c.speaker,c.target,c.value) for c in e.claims if c.kind=='check_claim'}, {('3号','2号','狼人'),('6号','5号','狼人')})
        self.assertEqual(len(snap.possibilities(1)[0]),60)

    def run_sdk(self, code):
        env={k:os.environ[k] for k in ('PATH','SYSTEMROOT','WINDIR','TEMP','TMP','TMPDIR','HOME','USERPROFILE','LOCALAPPDATA','LANG','LC_ALL') if k in os.environ}
        env.update(PYTHONPATH=str(ROOT/'werewolf'), PYTHONUTF8='1', PYTHONDONTWRITEBYTECODE='1',
                   OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MODEL_NAME='offline-e04', API_KEY='offline-test',
                   BASE_URL='http://127.0.0.1:1', WEREWOLF_IFLOW_TRANSPORT_MODE='off',
                   WEREWOLF_SHARED_INTEL='1',WEREWOLF_CORE_SHADOW='off',WEREWOLF_RELATION_SHADOW='off',
                   WEREWOLF_BAYES_MODE='on',WEREWOLF_CSP_MODE='on')
        r=subprocess.run([sys.executable,'-c',code],cwd=ROOT,env=env,text=True,encoding='utf8',capture_output=True,timeout=90)
        self.assertEqual(r.returncode,0,r.stdout+r.stderr)

    def test_real_sdk_perceive_and_runtime_log(self):
        code = r'''
import sys, logging, json, importlib.metadata
from unittest.mock import patch
from fastapi.testclient import TestClient
from agent_build_sdk.sdk.role_agent import BasicRoleAgent
BasicRoleAgent.llm_caller=lambda *a,**k: None
# Permit only CPython's self-contained TCP socketpair construction, used by
# Windows asyncio for its wakeup channel. Never permit arbitrary loopback HTTP.
import socket
fallback = getattr(socket, '_fallback_socketpair', None)
pair_code = getattr(fallback, '__code__', None)
def deny(event,args):
    if event == 'socket.connect' and pair_code is not None:
        frame = sys._getframe(1)
        if frame.f_code is pair_code and len(args) == 2:
            sock, addr = args
            listener = frame.f_locals.get('lsock')
            if (sock is frame.f_locals.get('csock') and type(sock) is socket.socket
                and type(listener) is socket.socket
                and sock.family == listener.family == socket.AF_INET
                and isinstance(addr, tuple) and len(addr) == 2
                and addr[0] == '127.0.0.1' and type(addr[1]) is int
                and 0 < addr[1] <= 65535 and listener.getsockname() == addr):
                return
    if event in ('socket.connect','socket.getaddrinfo','socket.gethostbyname',
                 'socket.gethostbyname_ex','socket.gethostbyaddr','socket.getnameinfo',
                 'socket.sendto','socket.sendmsg'):
        raise RuntimeError('offline network guard')
sys.addaudithook(deny)
# Both the native path and the Windows-style TCP fallback are exercised even
# on Linux. A missing fallback is an explicit test failure, not a silent skip.
if FORCE_TCP_PAIR:
    assert fallback is not None, 'CPython socketpair fallback missing'
    socket.socketpair = fallback
with socket.socket() as sock:
    for addr in (('127.0.0.1', 1), ('192.0.2.1', 80)):
        try:
            sock.connect(addr)
        except RuntimeError as exc:
            assert str(exc) == 'offline network guard', exc
        else:
            raise AssertionError('unexpected ordinary connect')
try:
    socket.getaddrinfo('offline-e04.invalid', 80)
except RuntimeError as exc:
    assert str(exc) == 'offline network guard', exc
else:
    raise AssertionError('unexpected DNS lookup')
with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
    try:
        sock.sendto(b'blocked', ('127.0.0.1', 1))
    except RuntimeError as exc:
        assert str(exc) == 'offline network guard', exc
    else:
        raise AssertionError('unexpected UDP send')
a, b = socket.socketpair()
try:
    b.settimeout(1)
    a.sendall(b'ok')
    assert b.recv(2) == b'ok'
finally:
    a.close(); b.close()
import app
rows=[]
class Sink(logging.Handler):
    def emit(self,r): rows.append(r.getMessage())
app.logger.addHandler(Sink())
app._log_runtime_versions()
report=json.loads(rows[-1].split('[RUNTIME-VERSIONS] ',1)[1]); assert set(report)=={'python','openai','httpx','werewolf-agent-build-sdk'}
assert report['werewolf-agent-build-sdk']==importlib.metadata.version('werewolf-agent-build-sdk')=='0.0.4'
assert 'offline-test' not in rows[-1]
with patch('importlib.metadata.version',side_effect=RuntimeError('secret error text')):
    app._log_runtime_versions()
assert 'secret error text' not in rows[-1] and rows[-1].count('unknown')==3
from canonical_evidence import collect
with TestClient(app.app) as client:
    def send(route,**data):
        r=client.post('/agent/'+route,json=data); assert r.status_code==200 and r.json()['success'],r.text
        return r.json()
    for role in ('villager','witch','seer'):
        for i in range(6):
            from shared_strategy import SEATS
            a,b,c,d,e,f=SEATS[i:]+SEATS[:i]
            send('init');send('perceive',role=role,status='start',name=a,round=1,message='')
            send('perceive',role=role,status='night_info',round=1,message='平安夜')
            send('perceive',role=role,status='discuss',round=1,name=b,message=f'我是预言家。昨晚查验{d}是狼人。{c}对跳预言家并查杀{e}。')
            obj=app.agent.role_agent_map[role]
            snap=app._SHARED_STORE.freeze_vote(role,1)
            assert {(r.speaker,r.target,r.value) for r in collect(snap).claims if r.kind=='check_claim'}=={(b,d,'狼人')}
            if role=='villager':
                assert {(r['speaker'],r['target'],r['verdict']) for r in obj.memory.load_variable('public_seer_claims')}=={(b,d,'狼人')}
            if role=='witch':
                assert obj._seer_claims[b]['checks']==[(d,'狼人')],obj._seer_claims
            r=send('interact',role=role,status='vote',round=1,name=a,message=','.join(SEATS))
            assert r['result'] in SEATS and r['result']!=a,r
'''
        for force in (False, True):
            with self.subTest(force_tcp_socketpair=force):
                self.run_sdk('FORCE_TCP_PAIR = '+repr(force)+'\n'+code)

    def test_long_relation_frames_and_stale_reset(self):
        from core_vote_shadow import VoteShadow
        from relationship_evidence import analyze
        from unittest.mock import patch
        store=SharedStrategy();store.ingest('villager','start','1号')
        store.ingest('villager','night_info',None,'平安夜',1)
        for s in SEATS:
            for t in SEATS:
                if s != t:store.ingest('villager','discuss',s,f'我支持{t}。',1)
        votes={s:SEATS[(i+1)%6] for i,s in enumerate(SEATS)}
        for s,t in votes.items():store.ingest('villager','vote',s,t,1)
        store.ingest('villager','vote_result',None,'平票，无人出局',1)
        store.ingest('villager','night_info',None,'平安夜',2)
        class Sink:
            def __init__(self):self.lines=[]
            def info(self,fmt,payload): self.lines.append(fmt%payload)
            def warning(self,*args): self.lines.append(str(args))
        sink=Sink();shadow=VoteShadow(store,sink,core_enabled=False,relations_enabled=True)
        obs=shadow.capture('villager','1号',2,SEATS,None)
        self.assertIsNotNone(obs)
        shadow._run_relations(obs,'2号',88)
        self.assertGreater(len(sink.lines),1,sink.lines)
        self.assertTrue(all(len(line.encode())<=1200 and line.startswith('[RELATION-SHADOW-PART] ') for line in sink.lines))
        frames=[json.loads(line.split(' ',1)[1]) for line in sink.lines]
        self.assertEqual([x['part'] for x in frames], list(range(1,len(frames)+1)))
        self.assertTrue(all(x['total']==len(frames) and x['sha256']==frames[0]['sha256'] for x in frames))
        data=b''.join(base64.b64decode(x['data'],validate=True) for x in frames)
        self.assertEqual(hashlib.sha256(data).hexdigest(),frames[0]['sha256'])
        obj=json.loads(data);self.assertEqual(obj['request_id'],88);self.assertEqual(obj['role'],'villager')
        self.assertEqual(len(obj['relations']),min(24,len(analyze(obs.journal,2).relations)))
        self.assertNotIn('我支持',data.decode())
        store.ingest('villager','start','1号');sink.lines.clear()
        shadow._run_relations(obs,'2号',88);self.assertEqual(sink.lines,[])

if __name__=='__main__':unittest.main()
