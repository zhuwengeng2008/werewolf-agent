"""Pure mocked transport tests; no real network or credentials."""
import os
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'werewolf'))
from iflow_transport import IFlowTransport, _endpoint_supported


class FakeCompletion:
    def __init__(self, content='6号', reason='stop'):
        self.choices = [types.SimpleNamespace(message=types.SimpleNamespace(content=content),
                                              finish_reason=reason)]


class FakeClient:
    def __init__(self, **kwargs):
        self.options = kwargs
        self.calls = []
        self.reply = FakeCompletion()
        self.chat = self.completions = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


class TestIFlowTransport(unittest.TestCase):
    def setUp(self):
        self.clients = []
        def factory(**kwargs):
            client = FakeClient(**kwargs)
            self.clients.append(client)
            return client
        self.factory = factory
        self.params = dict(role='villager', status='discuss',
                           model_name='iflow/qwen3.8-flash',
                           base_url='https://apis.iflow.cn/v1', api_key='mock-only')

    def test_default_off_leaves_sdk_untouched(self):
        t = IFlowTransport(client_factory=self.factory)
        with patch.dict(os.environ, {}, clear=True):
            off = IFlowTransport(client_factory=self.factory)
        self.assertFalse(off.try_complete('prompt', **self.params)[0])
        self.assertEqual(self.clients, [])

    def test_speech_profile_exact_stage_and_provider_only(self):
        t = IFlowTransport(mode='speech', client_factory=self.factory)
        for status in ('skill', 'vote', 'wolf_speech'):
            self.assertFalse(t.try_complete('prompt', **dict(self.params, status=status))[0])
        for url in ('https://apis.iflow.cn.evil.com/v1', 'https://other.test/v1',
                    'https://[invalid', ''):
            self.assertFalse(t.try_complete('prompt', **dict(self.params, base_url=url))[0])
        self.assertFalse(t.try_complete('prompt', **dict(self.params, model_name='another-model'))[0])
        self.assertEqual(self.clients, [])
        done, text = t.try_complete('原提示', **self.params)
        self.assertTrue(done)
        self.assertEqual(text, '6号')
        self.assertEqual(len(self.clients), 1)
        self.assertEqual(self.clients[0].options['max_retries'], 0)
        self.assertEqual(self.clients[0].options['timeout'], 18.0)
        sent = self.clients[0].calls[-1]
        self.assertEqual(sent['extra_body'], {'enable_thinking': False})
        self.assertEqual(sent['messages'][-1], {'role': 'user', 'content': '原提示'})
        self.assertEqual(sent['temperature'], 0)

    def test_thinking_on_and_capped_timeout(self):
        t = IFlowTransport(mode='all', thinking='on', timeout_s=999,
                           client_factory=self.factory)
        self.assertEqual(t.timeout_s, 24.0)
        self.assertEqual(t.try_complete('p', **dict(self.params, status='vote')),
                         (True, '6号'))
        self.assertEqual(self.clients[-1].calls[-1]['extra_body'], {'enable_thinking': True})

    def test_reject_truncated_content_and_server_errors_without_sdk_retry(self):
        t = IFlowTransport(mode='all', client_factory=self.factory)
        self.assertEqual(t.try_complete('p', **self.params), (True, '6号'))
        self.clients[0].reply = FakeCompletion('2号', 'length')
        self.assertEqual(t.try_complete('p', **self.params), (True, None))
        self.clients[0].reply = RuntimeError('simulated provider error, no network')
        self.assertEqual(t.try_complete('p', **self.params), (True, None))
        self.assertEqual(len(self.clients[0].calls), 3)

    def test_missing_key_is_not_an_attempt(self):
        t = IFlowTransport(mode='all', client_factory=self.factory)
        self.assertEqual(t.try_complete('p', **dict(self.params, api_key='')), (False, None))
        self.assertEqual(self.clients, [])

    def test_hostname_match_not_substring(self):
        self.assertTrue(_endpoint_supported('iflow/qwen3.8-flash', 'http://apis.iflow.cn/v1'))
        self.assertFalse(_endpoint_supported('iflow/qwen3.8-flash', 'http://apis.iflow.cn.evil.test'))


if __name__ == '__main__':
    unittest.main()
