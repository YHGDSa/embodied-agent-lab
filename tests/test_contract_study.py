import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from scripts import validate_contract as study
from embodied.planning_contract import FULL_PLAN_VERSION

class SplitStudy(unittest.TestCase):
    def test_disjoint_protocol_limits_resume_and_selection(self):
        seen=[]
        class Planner:
            def __init__(self,**kw):
                self.kw=kw; self.metrics=[]; self.discovery_metrics=[]
            def discover_model(self): pass
        def fake_run(seed,planner,recovery,**kw):
            seen.append((seed,recovery,planner))
            self.assertEqual(planner.kw['max_calls'],3 if recovery else 1)
            self.assertEqual(planner.kw['prompt_version'],FULL_PLAN_VERSION)
            self.assertIsNone(kw['fault'])
            self.assertEqual(kw['max_steps'],600)
            return {'seed':seed,'recovery':recovery,'success':False,'steps':0,'api_metrics':[],
                    'trace':[{'state':'plan'},{'state':'failed','error':'test failure','category':'test'}]}
        original_path=Path
        with tempfile.TemporaryDirectory() as tmp:
            def path(value):
                return original_path(tmp) if value=='artifacts/m1/contract_v2' else original_path(value)
            with patch.object(study,'Path',side_effect=path), patch.object(study,'load',return_value=('fake-only','')), \
                 patch.object(study,'DeepSeekPlanner',Planner), patch.object(study,'run',side_effect=fake_run), \
                 contextlib.redirect_stdout(io.StringIO()):
                with patch('sys.argv',['validate','--stage','evaluation']):
                    with self.assertRaisesRegex(RuntimeError,'Development must finish'):
                        study.main()
                with patch('sys.argv',['validate','--stage','development']): study.main()
                self.assertEqual([(s,r) for s,r,_ in seen],[(s,True) for s in range(12,16)])
                with patch('sys.argv',['validate','--stage','evaluation']): study.main()
                self.assertEqual([(s,r) for s,r,_ in seen[4:]],[(s,r) for s in range(16,28) for r in (False,True)])
                self.assertEqual(len({id(p) for _,_,p in seen}),28)
                self.assertTrue((original_path(tmp)/'selected_version.json').exists())
                with patch('sys.argv',['validate','--stage','evaluation']): study.main()
                self.assertEqual(len(seen),28)
                self.assertEqual(json.loads((original_path(tmp)/'development'/'summary.json').read_text())['expected_episodes'],4)
                self.assertEqual(json.loads((original_path(tmp)/'evaluation'/'summary.json').read_text())['expected_episodes'],24)
