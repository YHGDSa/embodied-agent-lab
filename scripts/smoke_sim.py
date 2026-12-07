"""Check native MuJoCo reset, physics stepping and RGB; this is not task success."""
import json
import platform
import time
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import imageio.v2 as imageio
import mujoco
import numpy as np


def main():
    out = Path("artifacts/smoke")
    out.mkdir(parents=True, exist_ok=True)
    gym.register_envs(gymnasium_robotics)
    env_id = "FetchPickAndPlace-v4"
    env = gym.make(env_id, render_mode="rgb_array", width=640, height=480)
    try:
        obs, _ = env.reset(seed=42)
        initial = obs["observation"].copy()
        start = time.perf_counter()
        frames = [env.render()]
        # Opening and moving the gripper checks actuation, without claiming a grasp.
        for _ in range(30):
            obs, _, terminated, truncated, _ = env.step(
                np.array([0.0, 0.0, 0.1, 1.0], dtype=np.float32)
            )
            frames.append(env.render())
            if terminated or truncated:
                break
        elapsed = time.perf_counter() - start
        displacement = float(np.linalg.norm(obs["observation"][:3] - initial[:3]))
        assert frames[0].shape == (480, 640, 3)
        assert np.isfinite(obs["observation"]).all()
        assert displacement > 1e-5, "Actuator did not move the end effector"
        imageio.imwrite(out / "frame.png", frames[-1])
        imageio.mimsave(out / "smoke.mp4", frames, fps=25)
        report = {
            "purpose": "environment smoke only; no pick/place success claim",
            "env_id": env_id,
            "seed": 42,
            "platform": platform.platform(),
            "python": platform.python_version(),
            "mujoco": mujoco.__version__,
            "gymnasium": gym.__version__,
            "gymnasium_robotics": gymnasium_robotics.__version__,
            "action_shape": list(env.action_space.shape),
            "observation_shape": list(obs["observation"].shape),
            "rgb_shape": list(frames[0].shape),
            "physics_steps": len(frames) - 1,
            "end_effector_displacement_m": displacement,
            "step_and_render_wall_seconds": elapsed,
        }
        (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()
