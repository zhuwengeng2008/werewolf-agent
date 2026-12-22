"""R04 P1 public plan: actual SDK/HTTP, local model fixture, no network."""
import os
from pathlib import Path
import subprocess
import sys
import unittest
from test_public_vote_intent_p1 import OFF_SPEECH, SHADOW_SPEECH

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = r'''
import sys
from threading import Event
from fastapi.testclient import TestClient
import app

app._VILLAGER_VOTE_TIMEOUT_S = 0.08  # test-only, exercise actual model deadline
role = app.agent.role_agent_map['villager']
calls = []
started, release, done = Event(), Event(), Event()
current_speech = ''

def fake_model(prompt):
    calls.append(prompt)
    if len(calls) == 1:
        return current_speech
    started.set()
    try:
        assert release.wait(3), 'test did not release the worker'
        return '4号'  # deliberately late; must not replace the submitted ballot
    finally:
        done.set()

role.llm_caller = fake_model
app._install_llm_probe(role, 'villager')
choices = '1号,3号,4号,5号,6号'
with TestClient(app.app) as client:
    def post(route, **fields):
        response = client.post('/agent/' + route, json=dict(role='villager', **fields))
        assert response.status_code == 200, response.text
        data = response.json()
        assert data['success'], data
        return data
    def notice(status, day=1, name=None, message=None):
        return post('perceive', status=status, round=day, name=name, message=message)
    def act(status, day=1, message=None):
        return post('interact', status=status, round=day, name='2号', message=message)
    def reset():
        assert client.post('/agent/init').json()['success']
        notice('start', name='2号')
        notice('night')
        notice('night_info', message='平安夜')
    for current_speech in sys.argv[1:]:
        calls.clear(); started.clear(); release.clear(); done.clear()
        reset()
        for seat, target in [('4号','3号'),('5号','3号'),('6号','3号'),('1号','4号')]:
            notice('discuss', name=seat, message=f'第1天我倾向投{target}，请补充能核对的发言和票型。')
        assert act('discuss')['result'] == current_speech
        notice('discuss', name='2号', message=current_speech)
        notice('discuss', name='3号', message='第1天我倾向投4号，请补充能核对的发言和票型。')
        try:
            vote = act('vote', message=choices)
            assert started.is_set() and not done.is_set(), 'expected the real bounded model path'
            assert vote == {'success': True, 'result': '3号'}, vote
            assert len(calls) == 2
        finally:
            release.set()
            assert done.wait(3), 'worker did not finish'
        assert act('vote', message='6号,5号,4号,3号,1号') == vote
        assert len(calls) == 2, 'retry must not start an extra model call'
        assert role._speech_plan(2, ['3号','4号']) == (None, '')
        notice('start', name='2号')
        assert role._speech_plan(1, ['3号','4号']) == (None, '')
    # Verify candidate membership and current public evidence override the plan.
    reset(); role.remember_speech_plan(1, '暂定主票3。', role.game_epoch)
    notice('discuss', name='6号', message='我是预言家，昨晚查验4号是狼人。今天建议投4号。')
    assert role.suggest_vote_fallback(choices.split(','), 1) == '4号'
    reset(); role.remember_speech_plan(2, '第一轮我投3号。', role.game_epoch)
    assert role._speech_plan(2, ['3号','4号']) == (None, '')
    role.remember_speech_plan(2, '本轮主票3。', role.game_epoch)
    assert role._speech_plan(2, ['3号','4号'])[0] == '3号'
    role.remember_speech_plan(2, '我不再投3号了。', role.game_epoch)
    assert role._speech_plan(2, ['3号','4号']) == (None, '')
    reset(); role.remember_speech_plan(1, '主票3。', role.game_epoch)
    notice('night_info', message='昨晚3号出局')
    assert role.suggest_vote_fallback(choices.split(','), 1) in ['1号','4号','5号','6号']
    reset(); role.remember_speech_plan(1, '主票3。', role.game_epoch)
    assert role.suggest_vote_fallback(['1号','4号','5号','6号'], 1) in ['1号','4号','5号','6号']
print('PASS public plan deadline, late result, retry, new evidence, legal choices, round and game')
'''

class TestVoteIntentWireP1(unittest.TestCase):
    def test_off(self):
        self.run_mode('off')

    def test_shadow(self):
        self.run_mode('shadow')

    def run_mode(self, mode):
        env = dict(os.environ, PYTHONPATH=str(ROOT / 'werewolf'), MODEL_NAME='offline-intent',
                   API_KEY='offline-test', BASE_URL='http://127.0.0.1:1', DIAG_STATIC_ACTIONS='0',
                   WEREWOLF_IFLOW_TRANSPORT_MODE='off', WEREWOLF_SHARED_INTEL='1',
                   WEREWOLF_CORE_SHADOW=mode, WEREWOLF_CORE_SHADOW_VALUE='1',
                   WEREWOLF_BAYES_MODE='off', WEREWOLF_CSP_MODE='off')
        run = subprocess.run([sys.executable, '-c', SCRIPT, OFF_SPEECH, SHADOW_SPEECH],
                             env=env, cwd=ROOT, capture_output=True, encoding='utf-8', timeout=35)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertIn('PASS public plan deadline', run.stdout)
        self.assertEqual(run.stderr.count('[VILLAGER-VOTE-MODEL-TIMEOUT]'), 2)
