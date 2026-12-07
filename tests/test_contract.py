import json
import unittest
from unittest.mock import patch
from embodied.m1 import DeepSeekPlanner, validate, run
from embodied.planning_contract import FULL_PLAN_VERSION, FULL_PLAN_PROMPT

class Contract(unittest.TestCase):
    def test_actual_messages_for_scene_states(self):
        fixtures = [(False,False,None,['approach','pick','lift','move_to_goal','release','home']),
                    (True,False,None,['lift','move_to_goal','release','home']),
                    (True,True,None,['move_to_goal','release','home']),
                    (False,True,'physical verification failed: lift',['approach','pick','lift','move_to_goal','release','home'])]
        for holding,lifted,error,skills in fixtures:
            with self.subTest(holding=holding,lifted=lifted,error=error):
                scene={'holding':holding,'lift_verified':lifted,'object':[1.3,.7,.425],
                       'gripper':[1.3,.7,.5], 'goal':[1.4,.8,.425]}
                expected={'actions':[{'skill':s,'object_id':'block'} for s in skills]}
                planner=DeepSeekPlanner(key='fake-only',model='deepseek-flash')
                def respond(req):
                    body=json.loads(req.data)
                    system=body['messages'][0]['content']
                    self.assertEqual(system,FULL_PLAN_PROMPT)
                    example=system.split('Complete initial-state JSON example (empty gripper, lift_verified=false):\n')[1].split('\n')[0]
                    self.assertEqual(len(json.loads(example)['actions']),6)
                    self.assertNotIn('{"actions":[{"skill":"approach","object_id":"block"}]}',system)
                    self.assertEqual(json.loads(body['messages'][1]['content']),{'scene':scene,'previous_error':error})
                    self.assertIn('COMPLETE REMAINING',system)
                    self.assertIn('independent physical Oracle',system)
                    return {'choices':[{'finish_reason':'stop','message':{'content':json.dumps(expected)}}]}
                with patch.object(planner,'request_json',side_effect=respond):
                    result=planner.plan(scene,error)
                self.assertEqual(result,expected)
                validate(result,scene)
                self.assertEqual(planner.metrics[0]['prompt_version'],FULL_PLAN_VERSION)
    def test_partial_plan_is_failure_without_rule_fallback(self):
        class Environment:
            def __init__(self,*a):
                self.steps=0; self.lift_seen=False
            def scene(self):
                return {'holding':False,'lift_verified':False,'object':[1.3,.7,.425],
                        'gripper':[1.3,.7,.5],'goal':[1.4,.8,.425]}
            def execute(self,skill):
                self.steps+=1
            def verify(self,skill):
                return True
            def success(self):
                return False
            def frame(self): pass
            def close(self): pass
        planner=DeepSeekPlanner(key='fake-only',model='deepseek-flash',max_calls=1)
        result={'choices':[{'finish_reason':'stop','message':{'content':'{"actions":[{"skill":"approach","object_id":"block"}]}'}}]}
        with patch('embodied.m1.Fetch',Environment), patch('embodied.m1.RulePlanner',side_effect=AssertionError('no fallback')), patch.object(planner,'request_json',return_value=result):
            report=run(12,planner,recovery=False)
        self.assertFalse(report['success'])
        self.assertEqual(report['steps'],1)
        self.assertTrue(any(t.get('error')=='terminal physical verification failed' for t in report['trace']))
    def test_bad_json_not_replaced(self):
        planner=DeepSeekPlanner(key='fake-only',model='deepseek-flash')
        with patch('embodied.m1.RulePlanner',side_effect=AssertionError('no fallback')), patch.object(planner,'request_json',return_value={'choices':[{'finish_reason':'stop','message':{'content':'bad'}}]}):
            with self.assertRaisesRegex(RuntimeError,'not valid JSON'):
                planner.plan({'holding':False,'lift_verified':False})
