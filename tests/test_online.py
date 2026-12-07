import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from scripts import evaluate_online as study

class Study(unittest.TestCase):
    def test_summary_counts(self):
        r = {'seed': 6, 'group': 'drop_after_lift', 'recovery': True, 'success': True, 'steps': 200,
             'api_metrics': [{'usage': {'total_tokens': 10}, 'latency_seconds': 2}, {'usage':None,'latency_seconds':3}],
             'trace': [{'state':'plan'}, {'state':'fault_injected'}, {'state':'plan'}]}
        m = study.episode_metrics(r)
        self.assertTrue(m['entered_recovery'])
        self.assertFalse(m['first_plan_success'])
        self.assertTrue(m['fault_injected'])
        self.assertEqual(m['api_calls'],2)
        self.assertEqual(m['unknown_usage_calls'],1)
        self.assertEqual(m['api_wait_seconds'],5)
    def test_fixed_pairs_resume_and_new_planner(self):
        planners=[]
        class FakePlanner:
            def __init__(self, **kw):
                self.kw=kw
                self.metrics=[]
                self.discovery_metrics=[]
                planners.append(self)
            def discover_model(self):
                pass
        def fake_run(seed, planner, recovery, **kw):
            self.assertEqual(planner.kw['max_calls'],3 if recovery else 1)
            self.assertEqual(kw['max_steps'],600)
            self.assertEqual(kw['fault'],None if seed<6 else 'drop_after_lift')
            return {'seed':seed,'recovery':recovery,'success':False,'steps':0,'trace':[], 'api_metrics':[]}
        with tempfile.TemporaryDirectory() as d, patch('sys.argv',['evaluate_online','--out',d]), \
             patch.object(study,'load',return_value=('fake-only','ignored')), \
             patch.object(study,'DeepSeekPlanner',FakePlanner), \
             patch.object(study,'run',side_effect=fake_run) as run, contextlib.redirect_stdout(io.StringIO()):
            study.main()
            self.assertEqual(run.call_count,24)
            self.assertEqual(len(planners),25) # one discovery + 24 distinct planners
            study.main()
            self.assertEqual(run.call_count,24)
            # A checkpoint without a completed report is preserved as interrupted, not rerun.
            out=Path(d)
            (out/'episode_00_0.json').unlink()
            study.main()
            self.assertEqual(run.call_count,24)
            r=json.loads((out/'episode_00_0.json').read_text())
            self.assertEqual(r['trace'][-1]['category'],'interrupted')
            with patch('sys.argv',['evaluate_online','--out',d,'--max-tokens','999']):
                with self.assertRaisesRegex(RuntimeError,'Protocol differs'):
                    study.main()
