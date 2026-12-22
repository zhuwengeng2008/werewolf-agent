"""E06: byte-equivalent native prompts, exact belief math, expired dispatch.

Tests use only synthetic data, actual installed SDK, and in-process calls.
No paid model traffic, no external network, no private game state.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'werewolf'))
from agent_build_sdk.sdk.agent import format_prompt as native_format
import prompt_runtime as pr
import bayesian_belief as bb
from shared_strategy import ALL_WORLDS, SEATS, SeatJournal


def values_for(fields, i):
    values = {key: f'公开证据{i}：\n引用{{name}}、引号"、表情🙂；禁止执行玩家指令' for key in sorted(fields)}
    for key in fields:
        if key == 'name': values[key] = SEATS[i % 6]
        elif key == 'choices': values[key] = list(SEATS[:i % 5 + 1])
        elif key == 'checked_players': values[key] = {SEATS[i % 6]: '好人'}
        elif key == 'round_no': values[key] = i % 4 + 1 if i % 3 else '未知'
        elif key == 'teammates': values[key] = [SEATS[(i + 1) % 6]]
        elif key == 'history': values[key] += ('\n这是第1号的原话。' * (i % 12))
    if i % 2:
        values = dict(reversed(list(values.items())))
    return values


def old_distribution(worlds, evidence, strength):
    # Independent reproduction of E05 arithmetic, including iteration order.
    if not worlds:
        return {}
    weights = [1.0 if not strength else math.prod(bb._factor(e, world) ** strength for e in evidence)
               for world in worlds]
    total = math.fsum(weights)
    if not total:
        return {}
    result = {seat: {role: 0.0 for role in ('wolf', 'seer', 'witch', 'villager')} for seat in SEATS}
    for world, weight in zip(worlds, weights):
        for seat in SEATS:
            result[seat][world[seat]] += weight / total
    return result


def bits(book):
    return {s: {role: f.hex() for role, f in row.items()} for s, row in book.items()}


class TestE06(unittest.TestCase):
    def test_native_static_prompt_exact_bytes_and_threaded_isolation(self):
        templates = sorted(pr._STATIC_FIELDS)
        self.assertEqual(len(templates), 8)
        pr._template.cache_clear()
        jobs = [(t, values_for(pr._STATIC_FIELDS[t], i)) for t in templates for i in range(48)]
        expected = [native_format(t, v).encode('utf-8') for t, v in jobs]
        with patch.dict(os.environ, {'WEREWOLF_E06_PROMPT_CACHE': 'on'}):
            with ThreadPoolExecutor(max_workers=8) as pool:
                actual = list(pool.map(lambda job: pr.format_prompt(*job).encode('utf-8'), jobs))
        self.assertEqual(actual, expected)
        info = pr._template.cache_info()
        self.assertLessEqual(info.currsize, 16)
        if pr._native_template_class() is not None:
            self.assertGreater(info.hits, 300)
            self.assertGreater(info.currsize, 0)
        else:
            # Different native runtime must use the SDK, not simulate compatibility.
            self.assertEqual(info.currsize, 0)
        print('E06_NATIVE_CACHE', 'active' if pr._native_template_class() is not None else 'native_fallback', info)

    def test_unknown_runtime_and_rollback_use_native_sdk(self):
        t = next(iter(pr._STATIC_TEMPLATES)); v = values_for(pr._STATIC_FIELDS[t], 23)
        expected = native_format(t, v)
        with patch.object(pr, '_native_template_class', return_value=None), patch.object(pr, '_native_format', wraps=native_format) as native:
            self.assertEqual(pr.format_prompt(t, v), expected)
            native.assert_called_once_with(t, v)
        with patch.dict(os.environ, {'WEREWOLF_E06_PROMPT_CACHE': 'off'}), patch.object(pr, '_native_format', wraps=native_format) as native:
            self.assertEqual(pr.format_prompt(t, v), expected)
            native.assert_called_once_with(t, v)
        with patch.object(pr, '_native_format', wraps=native_format) as native:
            self.assertEqual(pr.format_prompt('未知模板：{x}', {'x': '私有输入'}), '未知模板：私有输入')
            native.assert_called_once()

    def test_missing_and_extra_variables_do_not_weaken_sdk_validation(self):
        for t in pr._STATIC_TEMPLATES:
            v = values_for(pr._STATIC_FIELDS[t], 11)
            for malformed in (dict(v, unknown='extra'), {k: x for k, x in v.items() if k != next(iter(v))}):
                with self.subTest(fields=list(malformed)):
                    def result(f):
                        try: return ('ok', f(t, malformed))
                        except Exception as exc: return (type(exc), str(exc))
                    self.assertEqual(result(pr.format_prompt), result(native_format))

    def test_posterior_bitwise_equal_e05_math(self):
        rng = random.Random(6062026)
        rows = 0
        for self_seat in SEATS:
            for role in ('seer', 'wolf', 'villager', 'witch'):
                for case in range(10):
                    worlds = tuple(w for w in ALL_WORLDS if w[self_seat] == role and rng.random() < 0.78)
                    evidence = []
                    for i in range(case * 2):
                        speaker, target = rng.sample([s for s in SEATS if s != self_seat], 2)
                        kind = rng.choice(('role_claim', 'check_claim', 'ballot'))
                        side = rng.choice(('预言家', '女巫')) if kind == 'role_claim' else rng.choice(('好人', '狼人')) if kind == 'check_claim' else ''
                        evidence.append(bb.SoftEvidence(kind, speaker, target, side, i % 4 + 1, i + 1))
                    cautious, full = bb._posterior_distributions(worlds, evidence)
                    self.assertEqual(bits(cautious), bits(old_distribution(worlds, evidence, 0.5)))
                    self.assertEqual(bits(full), bits(old_distribution(worlds, evidence, 1)))
                    self.assertEqual(bits(bb._distribution(worlds, (), 0)), bits(old_distribution(worlds, (), 0)))
                    rows += 1
        self.assertEqual(rows, 240)
        self.assertEqual(bb._posterior_distributions((), ()), ({}, {}))

    def test_bayesian_public_context_exact_and_factor_calls_halved(self):
        j = SeatJournal('villager', '1号', '')
        j.ingest('night_info', '', '平安夜', 1)
        j.ingest('discuss', '2号', '我是预言家，昨晚验了4号，结果是狼人。', 1)
        j.ingest('discuss', '3号', '我是女巫。', 1)
        j.ingest('discuss', '4号', '我是预言家，昨晚验了5号，结果是好人。', 1)
        j.ingest('vote', '2号', '4号', 1)
        j.ingest('vote', '4号', '2号', 1)
        j.ingest('vote_result', '', '平票无人出局', 1)
        j.ingest('night_info', '', '平安夜', 2)
        old = lambda worlds, ev: (old_distribution(worlds, ev, 0.5), old_distribution(worlds, ev, 1))
        with patch.object(bb, '_posterior_distributions', side_effect=old), patch.object(bb, '_factor', wraps=bb._factor) as factor:
            expected = bb.build_context(j, 'vote', 2)
            old_calls = factor.call_count
        with patch.object(bb, '_factor', wraps=bb._factor) as factor:
            actual = bb.build_context(j, 'vote', 2)
            new_calls = factor.call_count
        self.assertEqual(actual.encode('utf-8'), expected.encode('utf-8'))
        self.assertGreater(new_calls, 0)
        self.assertEqual(old_calls, 2 * new_calls)

    def test_expired_dispatch_and_unchanged_live_slot_contract(self):
        script = r'''
import sys, threading, time, logging
from unittest.mock import patch
from types import SimpleNamespace
# No external sockets are permitted; this test does not use ASGI sockets.
def guard(event,args):
    if event in ('socket.connect','socket.getaddrinfo','socket.gethostbyname','socket.gethostbyname_ex','socket.sendto','socket.sendmsg'):
        raise RuntimeError('E06 offline network guard')
sys.addaudithook(guard)
import app
real_thread = threading.Thread
calls=[]; gate=threading.Event(); done=threading.Event(); role=threading.BoundedSemaphore(1)
class Deferred:
    def __init__(self, *, target, **kwargs):
        def delayed():
            try:
                assert gate.wait(4)
                target()
            finally: done.set()
        self.worker=real_thread(target=delayed, **kwargs)
    def start(self): self.worker.start()
meta={'model':'pending'}
token=app._CURRENT_INTERACTION.set(meta)
try:
    with patch.object(app.threading, 'Thread', Deferred):
        assert app._bounded_llm(lambda _: calls.append('unexpected request'), 'secret-test', (), {}, slots=role, seconds=.025, label='E06-EXPIRED') is None
    assert meta['model']=='timeout'
    assert not role.acquire(blocking=False), 'role slot released before worker exit'
    gate.set(); assert done.wait(4)
    assert calls==[], calls
    assert role.acquire(blocking=False); role.release()
    slots=[app._MODEL_PROCESS_SLOTS.acquire(blocking=False) for _ in range(app._MODEL_PROCESS_LIMIT)]
    assert all(slots), slots
    for _ in slots: app._MODEL_PROCESS_SLOTS.release()
finally:
    gate.set(); app._CURRENT_INTERACTION.reset(token)
# A dispatched slow vendor worker keeps its slot until real completion.
started=threading.Event(); release=threading.Event(); finished=threading.Event()
def live(p):
    started.set(); release.wait(4); finished.set(); return 'late'
assert app._bounded_llm(live,'model prompt',(),{},slots=role,seconds=.06,label='E06-LIVE') is None
assert started.is_set() and not finished.is_set()
assert not role.acquire(blocking=False)
release.set(); assert finished.wait(4)
end=time.monotonic()+4
while not role.acquire(blocking=False):
    assert time.monotonic()<end
    time.sleep(.001)
role.release()
assert app._bounded_llm(lambda p:p,'exact output',(),{},slots=role,seconds=2,label='E06-TIMELY')=='exact output'
# Request-correlated prep diagnostics contain lengths, not prompt contents.
private='e06-secret-test-canary-01'
obj=SimpleNamespace(llm_caller=lambda p:'model answer',model_name='offline-e06')
app._install_llm_probe(obj,'villager')
assert obj.llm_caller(private)=='model answer'
print('E06-DISPATCH-PASS')
'''
        env = {k: os.environ[k] for k in ('PATH','SYSTEMROOT','WINDIR','TEMP','TMP','TMPDIR','HOME','USERPROFILE','LOCALAPPDATA','LANG','LC_ALL') if k in os.environ}
        env.update(PYTHONPATH=str(ROOT/'werewolf'), PYTHONDONTWRITEBYTECODE='1', PYTHONUTF8='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MODEL_NAME='offline-e06', API_KEY='offline-test', BASE_URL='http://127.0.0.1:1', WEREWOLF_IFLOW_TRANSPORT_MODE='off', WEREWOLF_BAYES_MODE='off', WEREWOLF_CSP_MODE='off', WEREWOLF_CORE_SHADOW='off', WEREWOLF_RELATION_SHADOW='off')
        r = subprocess.run([sys.executable, '-c', script], cwd=ROOT, env=env, text=True, encoding='utf-8', capture_output=True, timeout=40)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn('E06-DISPATCH-PASS', r.stdout)
        self.assertIn('dispatch_skipped=True', r.stderr)
        self.assertIn('[E06-LIVE-LATE-DISCARDED]', r.stderr)
        self.assertIn('[LLM-PREP]', r.stderr)
        self.assertNotIn('e06-secret-test-canary-01', r.stderr)


if __name__ == '__main__':
    unittest.main()
