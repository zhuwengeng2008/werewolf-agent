"""Real SDK + ASGI, blocked local model: finite admission across resets."""
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = r'''
import threading, time
from fastapi.testclient import TestClient
import app
app._speech_model_budget = lambda role: .06
app._VILLAGER_VOTE_TIMEOUT_S = .06
app._WITCH_DISCUSS_TIMEOUT_S = .06
app._WOLF_LLM_TIMEOUT_S = .06
release = threading.Event()
condition = threading.Condition()
calls, finished = [], []

def blocked(role):
    def model(prompt):
        with condition:
            calls.append(role)
            condition.notify_all()
        try:
            assert release.wait(12), 'test did not release worker'
            return '这是迟到的模型输出。' if role != 'wolf' else '1号'
        finally:
            with condition:
                finished.append(role)
                condition.notify_all()
    return model

for role, obj in app.agent.role_agent_map.items():
    obj.llm_caller = blocked(role)
    app._install_llm_probe(obj, role)

with TestClient(app.app) as client:
    def post(route, role=None, **kw):
        response = client.post('/agent/' + route, json=dict(role=role, **kw))
        assert response.status_code == 200 and response.json()['success'], response.text
        return response.json().get('result')
    def reset(role):
        post('init')
        post('perceive', role, status='start', name='2号', round=1,
             message='你的队友是4号' if role == 'wolf' else None)
    def action(role, status='discuss', day=1):
        start = time.monotonic()
        result = post('interact', role, status=status, name='2号', round=day,
                      message='1号,3号,4号,5号,6号' if status == 'vote' else None)
        assert time.monotonic()-start < 1.0, 'model budget not enforced'
        assert '迟到的模型输出' not in result
        return result
    try:
        reset('villager')
        action('villager')
        action('villager', 'vote')
        assert calls == ['villager'] * 2, calls
        # Speech and vote share one per-role pool, even across /init.
        reset('villager')
        action('villager')
        action('villager', 'vote')
        assert calls == ['villager'] * 2, calls
        reset('witch'); action('witch')
        reset('wolf'); action('wolf')
        assert len(calls) == 4, calls
        # All four occupied, even though the witch has a free role slot.
        reset('witch'); action('witch')
        assert len(calls) == 4, calls
    finally:
        release.set()
        with condition:
            assert condition.wait_for(lambda: len(calls)==len(finished), 3)
    # All slots must return; wait on the actual semaphores, not a fixed sleep.
    deadline=time.monotonic()+2
    while True:
        acquired=[]
        for _ in range(4):
            if app._MODEL_PROCESS_SLOTS.acquire(blocking=False):
                acquired.append(1)
        for _ in acquired:
            app._MODEL_PROCESS_SLOTS.release()
        if len(acquired)==4: break
        assert time.monotonic()<deadline, 'global slots leaked'
        time.sleep(.01)
    reset('villager')
    obj=app.agent.role_agent_map['villager']
    obj.llm_caller=lambda _: '我今天暂定主票3号。'
    app._install_llm_probe(obj,'villager')
    assert post('interact','villager',status='discuss',name='2号',round=1)=='我今天暂定主票3号。'
print('RESOURCE-P0-PASS')
'''

class TestResourceP0(unittest.TestCase):
    def test_shared_slots_and_process_bound(self):
        env = dict(os.environ, PYTHONPATH=str(ROOT/'werewolf'), MODEL_NAME='offline-resource',
                   API_KEY='offline-test', BASE_URL='http://127.0.0.1:1',
                   WEREWOLF_IFLOW_TRANSPORT_MODE='off', WEREWOLF_CORE_SHADOW='off',
                   WEREWOLF_BAYES_MODE='off', WEREWOLF_CSP_MODE='off',
                   VILLAGER_DISCUSS_TIMEOUT_S='8')
        run = subprocess.run([sys.executable,'-c',SCRIPT], env=env, cwd=ROOT,
                             capture_output=True, encoding='utf-8', timeout=35)
        self.assertEqual(run.returncode,0,run.stdout+run.stderr)
        self.assertIn('RESOURCE-P0-PASS',run.stdout)
        self.assertIn('scope=process',run.stderr)
        self.assertIn('scope=role',run.stderr)
        self.assertRegex(run.stderr,r'\[req=\d+\] \[VILLAGER-DISCUSS-MODEL-LATE-DISCARDED\]')
