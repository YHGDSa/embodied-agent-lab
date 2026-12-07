"""Verify adapter equivalence and actual ACT queue lifecycle without another physical rollout."""
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from run_new_m2_act import load_policy,tensor_obs,ROOT
from lerobot.envs.utils import preprocess_observation
from lerobot.envs.configs import AlohaEnv
import gymnasium as gym
import gym_aloha
import torch

env=gym.make('gym_aloha/AlohaTransferCube-v0',**AlohaEnv(task='AlohaTransferCube-v0').gym_kwargs)
assert env.spec.max_episode_steps==400
obs,_=env.reset(seed=42)
actual=tensor_obs(obs)
reference={k:v.cuda() for k,v in preprocess_observation(obs).items()}
assert actual.keys()==reference.keys()
for key in actual:
    assert torch.equal(actual[key],reference[key]),key
policy,meter,_=load_policy(False)
with torch.inference_mode():
    expected=policy.predict_action_chunk(reference)
    policy.reset()
    first=policy.select_action(actual)
    assert torch.equal(first,expected[:,0])
    assert len(policy._action_queue)==99
    meter.last_ms=None
    second=policy.select_action(actual)
    assert meter.last_ms is None and torch.equal(second,expected[:,1])
    policy.reset()
    assert len(policy._action_queue)==0
    assert all(not p.requires_grad or p.grad is None for p in policy.parameters())
result={'official_preprocessing_equal':True,'official_episode_limit_400':True,'first_action_matches_chunk':True,'second_action_from_queue_without_forward':True,'reset_clears_queue':True,'strict_checkpoint_load':True,'training_updates':0}
(ROOT/'contract_checks.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(result)
env.close()
