import io
import unittest
import urllib.error
from unittest.mock import patch
from embodied.m1 import DeepSeekPlanner, run

class API(unittest.TestCase):
    def test_model_discovery(self):
        planner = DeepSeekPlanner(key='test-only')
        with patch.object(planner, 'request_json', return_value={'data': [{'id': 'available-model'}]}):
            planner.discover_model()
        self.assertEqual(planner.model, 'available-model')
    def test_http_error_sanitized(self):
        planner = DeepSeekPlanner(key='test-only', model='test-model')
        error = urllib.error.HTTPError('https://api.deepseek.com/chat/completions', 401,
                                       'sensitive-body', {}, io.BytesIO(b'sensitive-body'))
        with patch('urllib.request.urlopen', side_effect=error):
            with self.assertRaisesRegex(RuntimeError, '^DeepSeek HTTP 401: API key rejected$'):
                planner.request_json(None)
    def test_auth_failure_not_retried(self):
        planner = DeepSeekPlanner(key='test-only', model='test-model')
        with patch.object(planner, 'plan', side_effect=RuntimeError('DeepSeek HTTP 401: API key rejected')) as mocked:
            report = run(42, planner)
        self.assertEqual(mocked.call_count, 1)
        self.assertFalse(report['success'])
        self.assertEqual(report['steps'], 0)

class Diagnostics(unittest.TestCase):
    def response(self, content, finish='stop'):
        return {'model': 'test-model', 'usage': {'total_tokens': 12},
                'choices': [{'finish_reason': finish, 'message': {'content': content}}]}
    def test_parse_cases_and_budget(self):
        from embodied.m1 import PlannerError
        for content, finish, expected in [('{}','stop','valid_json'), ('bad','stop','invalid_json'), ('{','length','output_truncated')]:
            planner = DeepSeekPlanner(key='test-only', model='test-model', max_calls=1, max_tokens=777)
            with patch.object(planner, 'request_json', return_value=self.response(content,finish)):
                try:
                    planner.plan({}, 'previous physical failure')
                except PlannerError:
                    pass
            metric = planner.metrics[0]
            self.assertEqual(metric['parse_result'], expected)
            self.assertEqual(metric['finish_reason'], finish)
            self.assertEqual(metric['replan_reason'], 'previous physical failure')
            self.assertEqual(metric['max_tokens'], 777)
            with self.assertRaisesRegex(RuntimeError, 'budget'):
                planner.plan({})
    def test_network_metric(self):
        from embodied.m1 import PlannerError
        planner = DeepSeekPlanner(key='test-only', model='test-model')
        with patch.object(planner, 'request_json', side_effect=PlannerError('network_error','network unavailable')):
            with self.assertRaises(PlannerError):
                planner.plan({})
        self.assertEqual(planner.metrics[0]['failure_category'], 'network_error')
        self.assertIsNone(planner.metrics[0]['usage'])
        self.assertGreaterEqual(planner.metrics[0]['latency_seconds'],0)
    def test_request_configuration(self):
        planner = DeepSeekPlanner(key='test-only', model='test-model', max_tokens=1234, thinking='disabled')
        def request(req):
            import json
            body = json.loads(req.data)
            self.assertEqual(body['max_tokens'],1234)
            self.assertEqual(body['thinking'],{'type':'disabled'})
            return self.response('{}')
        with patch.object(planner,'request_json',side_effect=request):
            planner.plan({})
