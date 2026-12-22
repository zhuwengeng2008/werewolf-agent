"""E07-S.1: deterministic real-thread tests of waiter/dispatch boundary.

No vendor calls, no real-clock millisecond assumptions. Simulates a coarse
monotonic clock independently of Event.wait and verifies both slot limits.
"""
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = r'''
import sys, threading, logging
from types import SimpleNamespace
from unittest.mock import patch

def deny(event,args):
    if event in ('socket.connect','socket.getaddrinfo','socket.gethostbyname','socket.gethostbyname_ex','socket.gethostbyaddr','socket.getnameinfo','socket.sendto','socket.sendmsg'):
        raise RuntimeError('offline network guard')
sys.addaudithook(deny)
import app

class Sink(logging.Handler):
    def __init__(self): super().__init__(); self.rows=[]
    def emit(self,r): self.rows.append(r.getMessage())
sink=Sink(); app.logger.addHandler(sink)

def slots_full():
    acquired=[]
    try:
        for _ in range(app._MODEL_PROCESS_LIMIT):
            if app._MODEL_PROCESS_SLOTS.acquire(blocking=False): acquired.append(1)
        assert len(acquired)==app._MODEL_PROCESS_LIMIT, acquired
    finally:
        for _ in acquired: app._MODEL_PROCESS_SLOTS.release()

def run_case(case):
    t0=10.0; budget=0.025; deadline=t0+budget
    clock=SimpleNamespace(value=t0)
    clock.monotonic=lambda: clock.value
    role=threading.BoundedSemaphore(1)
    worker_gate=threading.Event(); live_gate=threading.Event(); started=threading.Event()
    calls=[]; workers=[]; rows_before=len(sink.rows)
    hold_worker=case in ('early_wait','same_tick','past_deadline')
    class Deferred:
        def __init__(self, *, target, **kwargs):
            def run():
                if hold_worker: assert worker_gate.wait(5)
                target()
            self.worker=threading.Thread(target=run,**kwargs); workers.append(self.worker)
        def start(self):
            if case=='equal_before_wait': clock.value=deadline
            self.worker.start()
    class Completion:
        def __init__(self): self.event=threading.Event()
        def set(self): self.event.set()
        def wait(self,seconds):
            if hold_worker:
                clock.value={'early_wait':t0+0.015625,'same_tick':deadline,'past_deadline':t0+0.03125}[case]
                return False
            if case=='admitted_live':
                assert started.wait(5), 'worker was not admitted'
                clock.value=t0+0.015625
                return False
            return self.event.wait(5)
    proxy=SimpleNamespace(Thread=Deferred,Event=Completion,Lock=threading.Lock)
    def model(p):
        calls.append(p);started.set()
        if case=='admitted_live': assert live_gate.wait(5)
        if case=='model_error': raise ValueError('test-only')
        return 'exact-output'
    meta={'model':'pending'};token=app._CURRENT_INTERACTION.set(meta)
    try:
        with patch.object(app,'threading',proxy), patch.object(app,'time',clock):
            try:
                answer=app._bounded_llm(model,'synthetic-prompt',(),{},slots=role,seconds=budget,label='BOUNDARY-'+case)
                if hold_worker or case=='admitted_live':
                    assert answer is None and meta['model']=='timeout', (answer,meta)
                    assert not role.acquire(blocking=False), 'role slot returned early'
                    held=[]
                    try:
                        for _ in range(app._MODEL_PROCESS_LIMIT):
                            if app._MODEL_PROCESS_SLOTS.acquire(blocking=False): held.append(1)
                        assert len(held)==app._MODEL_PROCESS_LIMIT-1, held
                    finally:
                        for _ in held: app._MODEL_PROCESS_SLOTS.release()
                if hold_worker: assert not calls, calls
            finally:
                worker_gate.set(); live_gate.set()
                for w in workers:
                    w.join(5); assert not w.is_alive(), 'worker failed to exit'
        if case in ('early_wait','same_tick','past_deadline','equal_before_wait'):
            assert calls==[], (case,calls)
            assert answer is None and meta['model']=='timeout', (answer,meta)
            assert any('dispatch_skipped=True' in x for x in sink.rows[rows_before:]), sink.rows[rows_before:]
        elif case=='admitted_live':
            assert calls==['synthetic-prompt'] and answer is None, (calls,answer)
            assert any('LATE-DISCARDED' in x and 'dispatch_skipped=False' in x for x in sink.rows[rows_before:]), sink.rows[rows_before:]
        elif case=='model_error':
            assert calls==['synthetic-prompt'] and answer is None and meta['model']=='error'
        else:
            assert calls==['synthetic-prompt'] and answer=='exact-output'
        assert role.acquire(blocking=False); role.release(); slots_full()
    finally:
        app._CURRENT_INTERACTION.reset(token)
    print('BOUNDARY_PASS',case,flush=True)
run_case(sys.argv[1])
'''

class DispatchBoundaryTests(unittest.TestCase):
    def run_case(self, name):
        env = {k:os.environ[k] for k in ('PATH','SYSTEMROOT','WINDIR','TEMP','TMP','TMPDIR','HOME','USERPROFILE','LOCALAPPDATA','LANG','LC_ALL') if k in os.environ}
        env.update(PYTHONPATH=str(ROOT/'werewolf'),PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MODEL_NAME='offline-e07s1',API_KEY='offline-test',BASE_URL='http://127.0.0.1:1',WEREWOLF_IFLOW_TRANSPORT_MODE='off',WEREWOLF_BAYES_MODE='off',WEREWOLF_CSP_MODE='off')
        r = subprocess.run([sys.executable,'-c',SCRIPT,name],cwd=ROOT,env=env,text=True,encoding='utf-8',capture_output=True,timeout=40)
        self.assertEqual(r.returncode,0,r.stdout+r.stderr)
        self.assertIn('BOUNDARY_PASS '+name,r.stdout)

    def test_waiter_timeout_before_clock_deadline(self): self.run_case('early_wait')
    def test_waiter_timeout_at_same_clock_tick(self): self.run_case('same_tick')
    def test_worker_after_deadline(self): self.run_case('past_deadline')
    def test_worker_at_deadline_before_waiter_returns(self): self.run_case('equal_before_wait')
    def test_admitted_live_call_keeps_slots(self): self.run_case('admitted_live')
    def test_timely_call_is_unchanged(self): self.run_case('timely')
    def test_model_error_is_unchanged(self): self.run_case('model_error')

if __name__ == '__main__': unittest.main()
