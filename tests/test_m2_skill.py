import unittest
import inspect
import tempfile
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from embodied.m2_skill import SkillTransformer,SkillOracle,labelled_dataset,skill_input
from embodied.m2_integrated import weighted_l1

class SkillTests(unittest.TestCase):
    def test_labels_input_and_checkpoint(self):
        c=torch.load('artifacts/m2/pilot/training/checkpoint.pt',weights_only=True);stats={k:v.numpy() for k,v in c['statistics'].items()}
        e=dict(np.load('artifacts/m2/pilot/episode_100/transitions.npz'));x,y,mask,labels,cross=labelled_dataset([e],stats)
        self.assertEqual(x.shape[1],34);self.assertEqual(set(labels.tolist()),set(range(6)))
        np.testing.assert_array_equal(x[0].numpy(),skill_input(e['obs'][0],e['goal'][0],stats,int(labels[0])))
        self.assertTrue(cross.any());self.assertEqual(int(mask[-1].sum()),1)
        model=SkillTransformer().eval();self.assertEqual(model(x[:2]).shape,(2,8,4))
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'m.pt';torch.save(model.state_dict(),p);other=SkillTransformer().eval();other.load_state_dict(torch.load(p,weights_only=True))
            with torch.no_grad():torch.testing.assert_close(model(x[:2]),other(x[:2]),rtol=0,atol=0)
    def test_runtime_oracle_switch_timeout_no_expert_labels(self):
        class Env:
            def __init__(self):
                self.obs={'observation':np.zeros(25),'desired_goal':np.zeros(3)};self.height=0.;self.home=np.zeros(3);self.holding=False;self.placed=False
            def grasped(self):return self.holding
            def success(self):return self.placed
        e=Env();o=SkillOracle();e.obs['observation'][2]=.1
        self.assertEqual(o.after_action(e)['event'],'complete');self.assertEqual(o.skill,1)
        e.holding=True;o.after_action(e);self.assertEqual(o.skill,2)
        e.obs['observation'][5]=.07;o.after_action(e);self.assertEqual(o.skill,3)
        e.obs['observation'][5]=0;o.after_action(e);self.assertEqual(o.skill,4)
        e.holding=False;e.placed=True;o.after_action(e);self.assertEqual(o.skill,5)
        e.obs['observation'][:3]=0;o.after_action(e);self.assertTrue(o.done)
        o=SkillOracle();e.obs['observation'][2]=1
        for _ in range(99):self.assertIsNone(o.after_action(e))
        self.assertEqual(o.after_action(e)['event'],'timeout')
    def test_runtime_does_not_load_labels_or_execute_script(self):
        from scripts.run_m2_skill import run_group
        source=inspect.getsource(run_group)
        self.assertNotIn('phases(',source);self.assertNotIn('labelled_dataset',source);self.assertNotIn('.execute(',source)
        self.assertNotIn('np.load',source);self.assertIn('queue.clear()',source)
        self.assertIn('advance(e,action)',source)
    def test_future_padding_gradient(self):
        p=torch.ones(2,8,4,requires_grad=True);mask=torch.zeros(2,8);mask[:,0]=1
        loss=weighted_l1(p,torch.zeros_like(p),mask);loss.backward()
        self.assertEqual(float(p.grad[:,1:].abs().sum()),0)
        self.assertAlmostEqual(float(loss.detach()),.7,places=6)

class NetworkExecution(unittest.TestCase):
    def test_all_physical_actions_are_model_outputs_no_takeover(self):
        from scripts import run_m2_skill as runner
        class Env:
            def __init__(self,*a):
                self.obs={'observation':np.zeros(25),'desired_goal':np.zeros(3)};self.obs['observation'][2]=1
                self.home=np.zeros(3);self.height=0;self.steps=0
                self.env=type('Render',(),{'render':lambda _:np.zeros((16,16,3),dtype='uint8')})()
            def success(self):return False
            def grasped(self):return False
            def scene(self):return {'object':[0,0,0],'gripper':[0,0,1]}
            def close(self):pass
        class Model(torch.nn.Module):
            def forward(self,x):return torch.full((len(x),8,4),.2,device=x.device)
        class Writer:
            def append_data(self,*a):pass
            def close(self):pass
        captured=[]
        def advance(e,action):captured.append(action.copy());e.steps+=1
        stats={'x_mean':np.zeros(28,dtype='float32'),'x_std':np.ones(28,dtype='float32'),'a_mean':np.zeros(4,dtype='float32'),'a_std':np.ones(4,dtype='float32')}
        with tempfile.TemporaryDirectory() as d,patch.object(runner,'ROOT',Path(d)),patch.object(runner,'Fetch',Env),patch.object(runner,'advance',advance),patch.object(runner,'remaining',return_value=100),patch.object(runner.imageio,'get_writer',return_value=Writer()):
            r=runner.run_group(Model(),stats,[999],'unit',1)
        self.assertEqual(len(captured),100)
        np.testing.assert_array_equal(np.array(captured),np.full((100,4),.2,dtype='float32'))
        self.assertEqual(r[0]['first_failure'],'approach')
        class SwitchingModel(torch.nn.Module):
            def forward(self,x):
                values=.1+.1*torch.argmax(x[:,-6:],dim=1).float()
                return values[:,None,None].expand(-1,8,4)
        captured.clear()
        def switch_advance(e,action):
            captured.append(action.copy());e.steps+=1;e.obs['observation'][2]=.1
        with tempfile.TemporaryDirectory() as d,patch.object(runner,'ROOT',Path(d)),patch.object(runner,'Fetch',Env),patch.object(runner,'advance',switch_advance),patch.object(runner,'remaining',return_value=100),patch.object(runner.imageio,'get_writer',return_value=Writer()):
            runner.run_group(SwitchingModel(),stats,[999],'unit',4)
        self.assertEqual(len(captured),101)
        np.testing.assert_allclose(captured[0],.1,atol=1e-7)
        np.testing.assert_allclose(captured[1:],.2,atol=1e-7) # stale approach chunk was discarded

