"""One reset/step/RGB check; never controls evaluation episodes."""
from pathlib import Path
import json
import gymnasium as gym
import gym_aloha
import imageio.v3 as iio
import numpy as np

out = Path('artifacts/new_m2')
env = gym.make('gym_aloha/AlohaTransferCube-v0', obs_type='pixels_agent_pos')
obs, info = env.reset(seed=42)
iio.imwrite(out / 'sim_smoke.png', obs['pixels']['top'])
result = {'observation': {k: str(type(v)) for k,v in obs.items()},
          'rgb_shape': list(obs['pixels']['top'].shape), 'state_shape': list(obs['agent_pos'].shape),
          'action_shape': list(env.action_space.shape), 'max_steps': env.spec.max_episode_steps}
action = np.asarray(obs['agent_pos'], dtype=np.float32)
obs, reward, terminated, truncated, info = env.step(action)
result.update(step_reward=float(reward), finite_state=bool(np.isfinite(obs['agent_pos']).all()))
(out / 'sim_smoke.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(result)
env.close()
