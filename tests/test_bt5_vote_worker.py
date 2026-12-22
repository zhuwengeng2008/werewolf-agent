"""BT5: real OpenAI/HTTPX loopback and process lifecycle regression.
Only test-local HTTP servers, synthetic credentials and public game fixtures.
"""
import concurrent.futures
import ctypes
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "werewolf"))
from vote_worker import VoteWorkerPool, _frame, _MAX_FRAME
from iflow_transport import IFlowTransport


class Server:
    def __init__(self):
        self.calls = []
        self.condition = threading.Condition()
        self.release = threading.Event()
        self.disconnect = threading.Event()
        owner = self
        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            def log_message(self, *args):
                pass
            def do_POST(self):
                data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                text = data["messages"][-1]["content"]
                with owner.condition:
                    owner.calls.append({"data": data, "port": self.client_address[1],
                                        "path": self.path,
                                        "authorization": self.headers.get("Authorization")})
                    owner.condition.notify_all()
                if text == "block":
                    owner.release.wait(8)
                if text == "drip":
                    body = b'{"choices":[]}' + b" " * 24
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    try:
                        for x in body:
                            self.wfile.write(bytes([x]))
                            self.wfile.flush()
                            time.sleep(.07)
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        owner.disconnect.set()
                    return
                if text == "near":
                    time.sleep(11.1)
                if text == "error" or (text=="transient" and sum(
                        x["data"]["messages"][-1]["content"]=="transient" for x in owner.calls)==1):
                    status, body = 503, b'{"error":{"message":"test-only"}}'
                elif text=="backoff":
                    self.send_response(503)
                    self.send_header("Retry-After","5")
                    self.send_header("Content-Length","0")
                    self.end_headers()
                    return
                elif text == "empty":
                    status, body = 200, b'{"choices":[]}'
                elif text == "malformed":
                    status, body = 200, b'not-json'
                else:
                    status = 200
                    body = json.dumps({"id":"offline", "object":"chat.completion",
                        "created":0, "model":"iflow/qwen3.8-flash",
                        "choices":[{"index":0, "finish_reason":"stop",
                                    "message":{"role":"assistant","content":"4号"}}]}).encode()
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    owner.disconnect.set()
        self.http = ThreadingHTTPServer(("127.0.0.1",0),Handler)
        self.http.daemon_threads=True
        self.thread=threading.Thread(target=self.http.serve_forever,daemon=True)
        self.thread.start()
        self.url="http://127.0.0.1:%d/v1" % self.http.server_port

    def wait_calls(self, n, timeout=5):
        with self.condition:
            return self.condition.wait_for(lambda: len(self.calls)>=n, timeout)

    def close(self):
        self.release.set()
        self.http.shutdown()
        self.http.server_close()
        self.thread.join(3)


def args(url, seconds=5):
    return dict(model="iflow/qwen3.8-flash",base_url=url,api_key="bt5-mock-only",
                deadline=time.monotonic()+seconds)


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux-only opt-in path")
class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.env=patch.dict(os.environ,{"NO_PROXY":"*","no_proxy":"*"})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.server=Server()
        self.addCleanup(self.server.close)
        self.pool=VoteWorkerPool()
        self.addCleanup(self.pool.close)

    def ask(self, text="normal", seconds=5, **override):
        options=args(self.server.url, seconds)
        options.update(override)
        return self.pool.complete(text,**options)

    def active_pids(self):
        return [s.proc.pid for s in self.pool._slots if s.proc is not None and s.proc.poll() is None]

    def test_01_exact_sdk_payload(self):
        self.assertEqual(self.ask(),"4号")
        self.assertEqual(len(self.server.calls),1)
        c=self.server.calls[0]
        self.assertEqual(c["path"],"/v1/chat/completions")
        self.assertEqual(c["authorization"],"Bearer bt5-mock-only")
        self.assertEqual(c["data"],{"model":"iflow/qwen3.8-flash","messages":[
            {"role":"system","content":"You are a helpful assistant."},
            {"role":"user","content":"normal"}],"temperature":0})

    def test_02_reuse_across_ephemeral_callers(self):
        pids=[]; elapsed=[]
        for i in range(10):
            out=[]; start=time.monotonic()
            t=threading.Thread(target=lambda:out.append(self.ask("turn-"+str(i))))
            t.start();t.join(7)
            self.assertFalse(t.is_alive())
            self.assertEqual(out,["4号"])
            pids.extend(self.active_pids());elapsed.append(round(time.monotonic()-start,6))
        self.assertEqual(len(set(pids)),1)
        self.assertEqual(len(self.server.calls),10)
        self.assertEqual(len(set(c["port"] for c in self.server.calls)),1)
        print("BT5_REUSE "+json.dumps({"calls":10,"pids":pids,"seconds":elapsed,"tcp_connections":1}),flush=True)

    def test_03_drip_deadline_and_recovery(self):
        self.assertEqual(self.ask(),"4号")
        old=self.pool._slots[0].proc
        start=time.monotonic()
        self.assertIsNone(self.ask("drip",seconds=.45))
        elapsed=time.monotonic()-start
        self.assertLess(elapsed,1.4)
        self.assertIsNotNone(old.poll(),"old worker not reaped")
        self.assertIsNone(self.pool._slots[0].proc)
        self.assertTrue(self.server.disconnect.wait(3))
        self.assertEqual(self.ask(),"4号")
        self.assertNotEqual(self.pool._slots[0].proc.pid,old.pid)
        self.assertEqual(len(self.server.calls),3)
        print("BT5_DRIP "+json.dumps({"elapsed":elapsed,"reaped":True,"disconnect":True,"recovered":True}),flush=True)

    def test_04_two_workers_and_third_rejected(self):
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            f1=ex.submit(self.ask,"block",7)
            f2=ex.submit(self.ask,"block",7)
            try:
                self.assertTrue(self.server.wait_calls(2))
                self.assertEqual(len(self.active_pids()),2)
                start=time.monotonic()
                self.assertIsNone(self.ask("third",5))
                self.assertLess(time.monotonic()-start,.3)
                self.assertEqual(len(self.server.calls),2)
            finally:
                self.server.release.set()
            self.assertEqual(f1.result(timeout=8),"4号")
            self.assertEqual(f2.result(timeout=8),"4号")

    def test_05_preserve_sdk_retries_within_deadline(self):
        self.assertIsNone(self.ask("error",8))
        self.assertEqual(len(self.server.calls),3)
        self.assertEqual(self.active_pids(),[])
        self.assertEqual(self.ask(),"4号")
        self.assertEqual(len(self.server.calls),4)

    def test_06_empty_and_malformed(self):
        self.assertIsNone(self.ask("empty"))
        self.assertIsNone(self.ask("malformed"))
        self.assertEqual(len(self.server.calls),2)
        self.assertEqual(self.ask(),"4号")

    def test_07_expired_does_not_launch(self):
        self.assertIsNone(self.ask(deadline=time.monotonic()-1))
        self.assertEqual(self.active_pids(),[])
        self.assertEqual(self.server.calls,[])

    def test_08_oversize_does_not_launch(self):
        self.assertIsNone(self.ask("x"*(_MAX_FRAME+1)))
        self.assertEqual(self.active_pids(),[])
        self.assertEqual(self.server.calls,[])

    def test_09_child_crash_recovers(self):
        self.assertEqual(self.ask(),"4号")
        old=self.pool._slots[0].proc
        old.kill();old.wait(timeout=2)
        self.assertEqual(self.ask(),"4号")
        self.assertNotEqual(old.pid,self.pool._slots[0].proc.pid)

    def test_10_close_reaps_and_blocks_new_calls(self):
        self.assertEqual(self.ask(),"4号")
        old=self.pool._slots[0].proc
        self.pool.close()
        self.assertIsNotNone(old.poll())
        self.assertFalse(any(s.owner.is_alive() for s in self.pool._slots))
        self.assertIsNone(self.ask())
        self.assertEqual(len(self.server.calls),1)

    def test_11_credential_not_in_process_args_or_env(self):
        with patch.dict(os.environ,{"API_KEY":"test-parent-secret","MODEL_NAME":"secret-model","BASE_URL":"secret-url"}):
            self.assertEqual(self.ask(),"4号")
            pid=self.active_pids()[0]
            env=Path("/proc/%d/environ"%pid).read_bytes()
            argv=Path("/proc/%d/cmdline"%pid).read_bytes()
            for text in (b"test-parent-secret",b"bt5-mock-only",b"secret-model",b"secret-url"):
                self.assertNotIn(text,env+argv)

    def test_12_credential_rotation_recreates_connection(self):
        self.assertEqual(self.ask(),"4号")
        self.assertEqual(self.ask(api_key="bt5-new-mock"),"4号")
        self.assertEqual([c["authorization"] for c in self.server.calls],
                         ["Bearer bt5-mock-only","Bearer bt5-new-mock"])
        self.assertNotEqual(self.server.calls[0]["port"],self.server.calls[1]["port"])
        self.assertEqual(len(self.active_pids()),1)

    def test_13_stuck_resolver_killed(self):
        # Real OpenAI/HTTPX transport, patched resolver inside child only.
        with tempfile.TemporaryDirectory() as d:
            d=Path(d); marker=d/"resolver_entered"
            shim=d/"child.py"
            shim.write_text(
                "import sys,socket,time\nfrom pathlib import Path\n"
                "sys.path.insert(0,%r)\nimport vote_worker\n"
                "original=socket.getaddrinfo\n"
                "def resolver(host,*a,**kw):\n"
                "    if host=='localhost':\n"
                "        Path(%r).touch()\n        time.sleep(60)\n"
                "    return original(host,*a,**kw)\n"
                "socket.getaddrinfo=resolver\n"
                "vote_worker._child_main(int(sys.argv[1]))\n"
                % (str(ROOT/"werewolf"),str(marker)),encoding="utf-8")
            pool=VoteWorkerPool(program=shim)
            try:
                self.assertEqual(pool.complete("warm",**args(self.server.url)),"4号")
                old=pool._slots[0].proc
                self.assertIsNone(pool.complete("stuck",**args(self.server.url.replace("127.0.0.1","localhost"),1.1)))
                self.assertTrue(marker.exists(),"resolver fault did not trigger")
                self.assertIsNotNone(old.poll())
                self.assertEqual(pool.complete("recover",**args(self.server.url)),"4号")
                self.assertNotEqual(old.pid,pool._slots[0].proc.pid)
                self.assertEqual(len(self.server.calls),2)
            finally:
                pool.close()

    def test_14_parent_death_after_caller_thread_exit(self):
        # Adopt the orphan in the test process so it can be reaped here even
        # in a container whose PID 1 does not reap orphaned children.
        libc=ctypes.CDLL(None,use_errno=True)
        original=ctypes.c_int()
        self.assertEqual(libc.prctl(37,ctypes.byref(original),0,0,0),0)
        self.assertEqual(libc.prctl(36,1,0,0,0),0)
        parent=None; child=None
        script=("import sys,time,threading\nsys.path.insert(0,%r)\n"
                "from vote_worker import VoteWorkerPool\np=VoteWorkerPool()\n"
                "r=[]\nt=threading.Thread(target=lambda:r.append(p.complete('parent-death',model='iflow/qwen3.8-flash',base_url=%r,api_key='bt5-mock-only',deadline=time.monotonic()+5)))\n"
                "t.start();t.join();assert r==['4号'],r\n"
                "print(p._slots[0].proc.pid,flush=True)\ntime.sleep(30)\n"
                %(str(ROOT/"werewolf"),self.server.url))
        try:
            parent=subprocess.Popen([sys.executable,"-c",script],stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE,text=True)
            # Wait for server call and bounded readiness, without an unbounded read.
            import select
            self.assertTrue(select.select([parent.stdout],[],[],10)[0])
            child=int(parent.stdout.readline().strip())
            self.assertTrue(Path("/proc/%d"%child).exists())
            parent.kill();parent.wait(timeout=3)
            end=time.monotonic()+4
            reaped=False
            while time.monotonic()<end:
                try:
                    pid,_=os.waitpid(child,os.WNOHANG)
                except ChildProcessError:
                    pid=child if not Path("/proc/%d"%child).exists() else 0
                if pid==child:
                    reaped=True
                    break
                time.sleep(.04)
            self.assertTrue(reaped,"parent-death protection failed")
            child=None
        finally:
            if parent is not None:
                if parent.poll() is None:parent.kill()
                parent.wait(timeout=3)
                parent.stdout.close();parent.stderr.close()
            if child is not None:
                try:os.kill(child,9)
                except ProcessLookupError:pass
                try:os.waitpid(child,0)
                except ChildProcessError:pass
            libc.prctl(36,original.value,0,0,0)


    def test_15_prewarm_has_zero_model_calls(self):
        self.assertEqual(self.pool.warm(10),2)
        self.assertEqual(len(self.active_pids()),2)
        self.assertEqual(self.server.calls,[])
        self.assertEqual(self.ask(),"4号")
        self.assertEqual(len(self.server.calls),1)

    def test_16_transient_http_error_preserves_valid_answer(self):
        self.assertEqual(self.ask("transient",8),"4号")
        self.assertEqual(len(self.server.calls),2)
        self.assertEqual(self.server.calls[0]["data"],self.server.calls[1]["data"])

    def test_17_retry_after_beyond_deadline_is_cancelled(self):
        self.assertEqual(self.ask(),"4号")
        old=self.pool._slots[0].proc
        self.assertIsNone(self.ask("backoff",.6))
        self.assertIsNotNone(old.poll())
        self.assertEqual(len(self.server.calls),2)
        self.assertEqual(self.ask(),"4号")

    def test_18_keep_near_twelve_second_answer(self):
        self.assertEqual(self.ask(),"4号")
        start=time.monotonic()
        self.assertEqual(self.ask("near",12),"4号")
        elapsed=time.monotonic()-start
        self.assertGreaterEqual(elapsed,11)
        self.assertLess(elapsed,12)
        print("BT5_NEAR_DEADLINE "+json.dumps({"budget":12,"elapsed":elapsed,"answer":"legal"}),flush=True)



    def test_19_unreaped_child_keeps_existing_admission(self):
        slot=self.pool._slots[0]
        blocked=threading.Event()
        allow_reap=threading.Event()
        outcome=[]
        def simulated_call(*a):
            slot.retired=True
            return None
        def simulated_dispose():
            if allow_reap.is_set():
                slot.retired=False
                return True
            blocked.set()
            return False
        with patch.object(slot,"_call",side_effect=simulated_call), patch.object(slot,"_dispose",side_effect=simulated_dispose):
            t=threading.Thread(target=lambda:outcome.append(self.ask(seconds=.3)))
            t.start()
            try:
                self.assertTrue(blocked.wait(2))
                time.sleep(.4)
                self.assertTrue(t.is_alive(),"returned before retired child could be reaped")
                self.assertFalse(slot.lock.acquire(blocking=False),"admission released too early")
            finally:
                allow_reap.set()
                t.join(3)
            self.assertFalse(t.is_alive())
            self.assertEqual(outcome,[None])


    def test_20_warmup_deadline_kills_stalled_import_and_reaps(self):
        with tempfile.TemporaryDirectory() as d:
            program=Path(d)/"slow_child.py"
            program.write_text(
                "import sys,time\ntime.sleep(10)\n"
                "from vote_worker import _child_main\n"
                "_child_main(int(sys.argv[1]))\n", encoding="utf-8")
            pool=VoteWorkerPool(program=program)
            try:
                start=time.monotonic()
                self.assertEqual(pool.warm(.45),0)
                elapsed=time.monotonic()-start
                self.assertLess(elapsed,1.2,elapsed)
                end=time.monotonic()+2
                acquired=[]
                while time.monotonic()<end:
                    acquired=[]
                    for slot in pool._slots:
                        if slot.lock.acquire(blocking=False):acquired.append(slot)
                    if len(acquired)==2:break
                    for slot in acquired:slot.lock.release()
                    time.sleep(.02)
                self.assertEqual(len(acquired),2,"warmup slots not released after reap")
                for slot in acquired:
                    self.assertTrue(slot.proc is None or slot.proc.poll() is not None)
                    slot.lock.release()
                pool._program=ROOT/"werewolf"/"vote_worker.py"
                self.assertEqual(pool.warm(5),2)
            finally:
                pool.close()



class RouteTests(unittest.TestCase):
    def test_strict_endpoint(self):
        f=IFlowTransport._sdk_vote_endpoint
        self.assertEqual(f("iflow/qwen3.8-flash","https://apis.iflow.cn/v1/"),
                         "https://apis.iflow.cn/v1")
        for url in ("http://apis.iflow.cn/v1","https://apis.iflow.cn.evil/v1",
                    "https://apis.iflow.cn:444/v1","https://x@apis.iflow.cn/v1",
                    "https://apis.iflow.cn/v2","https://apis.iflow.cn/v1?x=1",
                    "https://apis.iflow.cn/v1#x"):
            self.assertIsNone(f("iflow/qwen3.8-flash",url))
        self.assertIsNone(f("other","https://apis.iflow.cn/v1"))

    def test_windows_platform_never_starts_linux_worker(self):
        with patch.dict(os.environ,{"WEREWOLF_IFLOW_VILLAGER_VOTE_MODE":"on"},clear=True), \
             patch("iflow_transport.sys.platform","win32"):
            t=IFlowTransport(mode="speech")
            result=t.try_complete_vote("P",role="villager",status="vote",
                model_name="iflow/qwen3.8-flash",deadline=time.monotonic()+3)
        self.assertEqual(result,(False,None))
        self.assertIsNone(t._vote_pool)

    def test_default_off_and_legacy_modes(self):
        with patch.dict(os.environ,{"WEREWOLF_IFLOW_VILLAGER_VOTE_MODE":"off"}):
            t=IFlowTransport(mode="speech")
        options=dict(role="villager",status="vote",model_name="iflow/qwen3.8-flash",
                     deadline=time.monotonic()+3)
        self.assertEqual(t.try_complete_vote("P",**options),(False,None))
        self.assertIsNone(t._vote_pool)
        with patch.dict(os.environ,{"WEREWOLF_IFLOW_VILLAGER_VOTE_MODE":"on"}):
            all_mode=IFlowTransport(mode="all")
            speech=IFlowTransport(mode="speech")
        self.assertEqual(all_mode.try_complete_vote("P",**options),(False,None))
        self.assertEqual(speech.try_complete_vote("P",**dict(options,role="seer")),(False,None))
        self.assertEqual(speech.try_complete_vote("P",**dict(options,status="discuss")),(False,None))


if __name__=="__main__":
    unittest.main()
