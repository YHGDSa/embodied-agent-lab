import copy
import unittest
import numpy as np
from embodied.m1 import Fetch, validate, GuardError, RulePlanner, FaultPlanner, run

class Guards(unittest.TestCase):
    def setUp(self):
        self.scene = {'object': [1.3,.7,.425], 'gripper': [1.3,.7,.5], 'goal': [1.4,.8,.425], 'holding': False, 'lift_verified': False}
    def test_rule_schema(self):
        self.assertEqual(len(validate(RulePlanner().plan(self.scene), self.scene)), 6)
    def test_invalid_plans(self):
        for plan in ({}, {'actions': []}, {'actions': [{'skill': 'teleport', 'object_id': 'block'}]},
                     {'actions': [{'skill': 'pick', 'object_id': 'other'}]},
                     {'actions': [{'skill': 'release', 'object_id': 'block'}]},
                     {'actions': [{'skill': 'pick', 'object_id': 'block', 'position': [1,2,3]}]}):
            with self.subTest(plan=plan), self.assertRaises(GuardError):
                validate(plan, self.scene)
    def test_bad_coordinates(self):
        for value in (float('nan'), float('inf'), 99):
            scene = copy.deepcopy(self.scene)
            scene['goal'][0] = value
            with self.assertRaises(GuardError):
                validate(RulePlanner().plan(scene), scene)
    def test_occupied(self):
        self.scene['holding'] = True
        with self.assertRaises(GuardError):
            validate({'actions': [{'skill': 'pick', 'object_id': 'block'}]}, self.scene)

class Physics(unittest.TestCase):
    def test_pick_place(self):
        r = run(42)
        self.assertTrue(r['success'])
        self.assertTrue(r['lift_verified'])
    def test_fault_recovery(self):
        self.assertFalse(run(42, FaultPlanner(), recovery=False)['success'])
        self.assertTrue(run(42, FaultPlanner())['success'])
    def test_drop_recovery(self):
        r = run(42, fault='drop_after_lift')
        self.assertTrue(r['success'])
        self.assertTrue(any(t['state'] == 'fault_injected' for t in r['trace']))
    def test_budget_and_no_false_success(self):
        r = run(42, max_steps=10)
        self.assertFalse(r['success'])
        self.assertEqual(r['steps'], 10)
    def test_initial_state_is_not_success(self):
        e = Fetch(42)
        try:
            self.assertFalse(e.success())
            self.assertFalse(e.grasped())
        finally:
            e.close()

if __name__ == '__main__':
    unittest.main()
