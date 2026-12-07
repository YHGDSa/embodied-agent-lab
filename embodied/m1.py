"""Fetch skill loop. Observations are simulator ground truth, skills are scripted."""
import json
import os
import time
import urllib.request
import urllib.error
from pathlib import Path

import gymnasium as gym
import gymnasium_robotics
import numpy as np
from embodied.planning_contract import FULL_PLAN_VERSION, FULL_PLAN_PROMPT

SKILLS = ('approach', 'pick', 'lift', 'move_to_goal', 'release', 'home')
LOW = np.array([1.0, .35, .40])
HIGH = np.array([1.65, 1.15, .85])


class GuardError(ValueError):
    pass


def validate(plan, scene):
    if not isinstance(plan, dict) or set(plan) != {'actions'}:
        raise GuardError('plan must contain only actions')
    actions = plan['actions']
    if not isinstance(actions, list) or not 1 <= len(actions) <= 8:
        raise GuardError('actions length must be 1..8')
    holding = scene['holding']
    for a in actions:
        if not isinstance(a, dict) or set(a) != {'skill', 'object_id'}:
            raise GuardError('action schema invalid')
        if a['skill'] not in SKILLS or a['object_id'] != 'block':
            raise GuardError('unknown skill or object')
        s = a['skill']
        if s in ('approach', 'pick') and holding:
            raise GuardError('gripper occupied')
        if s in ('lift', 'move_to_goal', 'release') and not holding:
            raise GuardError('gripper empty')
        if s == 'pick':
            holding = True
        if s == 'release':
            holding = False
    for key in ('object', 'gripper', 'goal'):
        p = np.asarray(scene[key], dtype=float)
        if p.shape != (3,) or not np.isfinite(p).all() or np.any(p < LOW) or np.any(p > HIGH):
            raise GuardError(f'{key} outside workspace or nonfinite')
    return actions


class Fetch:
    def __init__(self, seed=42, video=None, max_steps=600):
        gym.register_envs(gymnasium_robotics)
        self.env = gym.make('FetchPickAndPlace-v4', max_episode_steps=max_steps,
                            render_mode='rgb_array', width=640, height=480)
        # Supported environment configuration: goal sampled on tabletop at reset.
        self.env.unwrapped.target_in_the_air = False
        self.obs, _ = self.env.reset(seed=seed)
        self.height = float(self.obs['observation'][5])
        self.home = self.obs['observation'][:3].copy()
        self.steps = 0
        self.max_steps = max_steps
        self.video = video
        self.writer = None
        self.label = 'reset | simulator ground truth'
        self.lift_seen = False
        self.closed = False
        if video:
            import imageio.v2 as imageio
            Path(video).parent.mkdir(parents=True, exist_ok=True)
            self.writer = imageio.get_writer(video, fps=25)
            self.frame()

    def scene(self):
        o = self.obs['observation']
        return {'source': 'simulator_ground_truth', 'object_id': 'block',
                'object': o[3:6].tolist(), 'gripper': o[:3].tolist(),
                'goal': self.obs['desired_goal'].tolist(),
                'holding': bool(self.grasped()), 'lift_verified': self.lift_seen,
                'workspace': {'low': LOW.tolist(), 'high': HIGH.tolist()},
                'steps': self.steps}

    def grasped(self):
        o = self.obs['observation']
        # Independent physical evidence: proximity and both finger contacts.
        model, data = self.env.unwrapped.model, self.env.unwrapped.data
        import mujoco
        def body(geom):
            return mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[geom]))
        fingers = set()
        for c in data.contact[:data.ncon]:
            names = (body(c.geom1), body(c.geom2))
            if 'object0' in names:
                fingers.update(n for n in names if n and 'finger' in n)
        return len(fingers) >= 2 and np.linalg.norm(o[:3] - o[3:6]) < .045

    def frame(self):
        if self.writer:
            from PIL import Image, ImageDraw
            im = Image.fromarray(self.env.render())
            draw = ImageDraw.Draw(im)
            draw.rectangle((0, 0, 640, 52), fill='black')
            draw.text((8, 5), self.label, fill='white')
            draw.text((8, 28), f'step={self.steps} lifted={self.lift_seen} | scripted control', fill='white')
            self.writer.append_data(np.asarray(im))

    def step(self, target, grip):
        if self.steps >= self.max_steps or self.closed:
            raise RuntimeError('task step budget exhausted')
        if not np.isfinite(target).all() or np.any(target < LOW) or np.any(target > HIGH):
            raise GuardError('controller target outside workspace')
        action = np.r_[np.clip((target - self.obs['observation'][:3]) * 6, -1, 1), grip]
        self.obs, _, terminated, truncated, _ = self.env.step(action)
        self.steps += 1
        self.closed = terminated or truncated
        self.lift_seen = bool(self.lift_seen or (self.grasped() and self.obs['observation'][5] > self.height + .06))
        self.frame()

    def move(self, target, grip, limit=65):
        for _ in range(limit):
            self.step(target, grip)
            if np.linalg.norm(self.obs['observation'][:3] - target) < .008:
                return
        raise RuntimeError('skill movement timeout')

    def execute(self, skill):
        o = self.obs['observation']
        obj = o[3:6].copy()
        goal = self.obs['desired_goal'].copy()
        if skill == 'approach':
            self.move(obj + [0, 0, .10], 1)
        elif skill == 'pick':
            self.move(obj, 1)
            for _ in range(18):
                self.step(obj, -1)
        elif skill == 'lift':
            self.move(o[:3] + [0, 0, .12], -1)
        elif skill == 'move_to_goal':
            self.move(np.array([goal[0], goal[1], self.height + .12]), -1)
            self.move(goal + [0, 0, .008], -1)
        elif skill == 'release':
            for _ in range(24):
                self.step(goal + [0, 0, .008], 1)
        elif skill == 'home':
            self.move(o[:3] + [0, 0, .10], 1)
            self.move(self.home, 1)
        else:
            raise GuardError('unknown skill')

    def verify(self, skill):
        o = self.obs['observation']
        if skill == 'pick':
            return self.grasped()
        if skill == 'lift':
            return self.grasped() and o[5] > self.height + .06
        if skill == 'move_to_goal':
            return self.grasped() and np.linalg.norm(o[3:6] - self.obs['desired_goal']) < .04
        if skill in ('release', 'home'):
            return self.success()
        return np.linalg.norm(o[:3] - (o[3:6] + [0, 0, .10])) < .02

    def success(self):
        o = self.obs['observation']
        return bool(self.lift_seen and not self.grasped()
                    and np.linalg.norm(o[3:6] - self.obs['desired_goal']) < .04
                    and np.linalg.norm(self.env.unwrapped._utils.get_joint_qvel(self.env.unwrapped.model, self.env.unwrapped.data, 'object0:joint')[:3]) < .02
                    and np.all(o[9:11] > .025))

    def close(self):
        if self.writer:
            self.writer.close()
        self.env.close()


class RulePlanner:
    name = 'rule'
    def plan(self, scene, error=None):
        if scene['holding']:
            skills = ['move_to_goal', 'release', 'home'] if scene['lift_verified'] else list(SKILLS[2:])
        else:
            skills = list(SKILLS)
        return {'actions': [{'skill': s, 'object_id': 'block'} for s in skills]}


class FaultPlanner(RulePlanner):
    name = 'fault'
    def __init__(self, fault='invalid_object'):
        self.calls = 0
        self.fault = fault
    def plan(self, scene, error=None):
        plan = super().plan(scene, error)
        self.calls += 1
        if self.calls == 1:
            if self.fault == 'invalid_object':
                plan['actions'][0]['object_id'] = 'missing'
            elif self.fault == 'premature_release':
                plan['actions'] = [{'skill': 'release', 'object_id': 'block'}]
        return plan


class PlannerError(RuntimeError):
    def __init__(self, category, message):
        self.category = category
        super().__init__(message)


class DeepSeekPlanner:
    name = 'deepseek'
    def __init__(self, max_calls=3, timeout=45, key=None, model=None, max_tokens=2048, thinking='disabled', on_metric=None, prompt_version=FULL_PLAN_VERSION):
        self.key = key or os.environ.get('DEEPSEEK_API_KEY')
        if not self.key:
            raise RuntimeError('DEEPSEEK_API_KEY is not configured')
        self.model = model or os.environ.get('DEEPSEEK_MODEL')
        self.calls = 0
        self.max_calls = max_calls
        self.timeout = timeout
        if max_tokens < 1 or thinking not in ('enabled', 'disabled'):
            raise ValueError('invalid token budget or thinking mode')
        self.max_tokens = max_tokens
        self.thinking = thinking
        self.on_metric = on_metric
        if prompt_version not in (FULL_PLAN_VERSION, 'm1-original-v1'):
            raise ValueError('unknown prompt version')
        self.prompt_version = prompt_version
        self.metrics = []
        self.discovery_metrics = []

    def discover_model(self):
        req = urllib.request.Request('https://api.deepseek.com/models', headers={
            'Authorization': 'Bearer ' + self.key})
        start = time.perf_counter()
        metric = {'kind': 'model_discovery', 'status': 'started'}
        self.discovery_metrics.append(metric)
        try:
            result = self.request_json(req)
            metric['status'] = 'ok'
        except Exception:
            metric['status'] = 'failed'
            raise
        finally:
            metric['latency_seconds'] = time.perf_counter() - start
        models = [m['id'] for m in result.get('data', []) if isinstance(m.get('id'), str)]
        if not models:
            raise RuntimeError('API returned no available models')
        if self.model and self.model not in models:
            raise RuntimeError('Configured model is unavailable. Available IDs: ' + ', '.join(models))
        if not self.model:
            self.model = next((m for m in models if 'flash' in m or m == 'deepseek-chat'), models[0])

    def request_json(self, req):
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            hints = {400: 'request or model parameters invalid', 401: 'API key rejected',
                     402: 'account balance insufficient', 403: 'access denied',
                     404: 'endpoint or model unavailable', 422: 'request parameters invalid',
                     429: 'rate limited'}
            # No response body/headers in logs: they may contain sensitive content.
            raise PlannerError('http_' + str(exc.code), 'DeepSeek HTTP ' + str(exc.code) + ': ' + hints.get(exc.code, 'server request failed')) from None
        except (urllib.error.URLError, TimeoutError):
            raise PlannerError('network_error', 'DeepSeek network request failed or timed out') from None

    def plan(self, scene, error=None):
        if not self.model:
            self.discover_model()
        if self.calls >= self.max_calls:
            raise RuntimeError('API call budget exhausted')
        self.calls += 1
        prompt = ('Return JSON only: {"actions":[{"skill":"approach","object_id":"block"}]}. '
                  'Task: pick block, lift at least 0.06m, place on tabletop goal, release, retreat home. '
                  'Allowed skills in usual order: approach, pick, lift, move_to_goal, release, home. '
                  'Use current holding state to recover. No coordinates or other fields.')
        if self.prompt_version == FULL_PLAN_VERSION:
            prompt = FULL_PLAN_PROMPT
        body = {'model': self.model, 'messages': [{'role': 'system', 'content': prompt},
                {'role': 'user', 'content': json.dumps({'scene': scene, 'previous_error': error})}],
                'response_format': {'type': 'json_object'}, 'max_tokens': self.max_tokens,
                'thinking': {'type': self.thinking}}
        req = urllib.request.Request('https://api.deepseek.com/chat/completions',
              data=json.dumps(body).encode('utf-8'), headers={
              'Authorization': 'Bearer ' + self.key, 'Content-Type': 'application/json'})
        metric = {'call': self.calls, 'kind': 'planning', 'status': 'started',
                  'prompt_version': self.prompt_version, 'replan_reason': error, 'max_tokens': self.max_tokens,
                  'thinking_requested': self.thinking, 'finish_reason': None,
                  'parse_result': 'not_received', 'usage': None}
        self.metrics.append(metric)
        if self.on_metric:
            self.on_metric()
        start = time.perf_counter()
        try:
            result = self.request_json(req)
            metric.update(usage=result.get('usage'), model=result.get('model'))
            try:
                choice = result['choices'][0]
                metric['finish_reason'] = choice.get('finish_reason')
                message = choice['message']
                content = message.get('content')
                metric['content_chars'] = len(content) if isinstance(content, str) else 0
                metric['reasoning_content_present'] = bool(message.get('reasoning_content'))
            except (KeyError, IndexError, TypeError):
                raise PlannerError('invalid_response', 'DeepSeek response envelope invalid') from None
            if metric['finish_reason'] == 'length':
                metric['parse_result'] = 'output_truncated'
                raise PlannerError('output_truncated', 'DeepSeek output truncated (finish_reason=length)')
            try:
                plan = json.loads(content)
            except (json.JSONDecodeError, TypeError):
                metric['parse_result'] = 'invalid_json'
                raise PlannerError('invalid_json', 'DeepSeek output is not valid JSON') from None
            metric['parse_result'] = 'valid_json'
            metric['status'] = 'ok'
            return plan
        except Exception as exc:
            metric['status'] = 'failed'
            metric['failure_category'] = getattr(exc, 'category', 'invalid_response')
            raise
        finally:
            metric['latency_seconds'] = time.perf_counter() - start
            if self.on_metric:
                self.on_metric()



def run(seed=42, planner=None, recovery=True, video=None, max_steps=600, fault=None, on_update=None):
    planner = planner or RulePlanner()
    env = Fetch(seed, video, max_steps)
    class Trace(list):
        def append(self, entry):
            super().append(entry)
            if on_update:
                on_update(self, env)
    trace = Trace()
    error = None
    success = False
    injected = False
    try:
        for attempt in range(3 if recovery else 1):
            try:
                scene = env.scene()
                trace.append({'state': 'plan', 'attempt': attempt, 'replan_reason': error, 'scene': scene})
                plan = planner.plan(scene, error)
                trace.append({'state': 'validate', 'plan': plan})
                actions = validate(plan, scene)
                for action in actions:
                    skill = action['skill']
                    # Recheck physical preconditions immediately before execution.
                    validate({'actions': [action]}, env.scene())
                    env.label = f'execute {skill} | guard passed'
                    trace.append({'state': 'execute', 'skill': skill, 'step': env.steps})
                    env.execute(skill)
                    if fault == 'drop_after_lift' and skill == 'lift' and not injected:
                        injected = True
                        trace.append({'state': 'fault_injected', 'fault': fault, 'step': env.steps})
                        for _ in range(20):
                            env.step(env.obs['observation'][:3].copy(), 1)
                    ok = env.verify(skill)
                    trace.append({'state': 'verify', 'skill': skill, 'ok': bool(ok), 'scene': env.scene()})
                    if not ok:
                        raise RuntimeError(f'physical verification failed: {skill}')
                success = env.success()
                if success:
                    break
                raise RuntimeError('terminal physical verification failed')
            except (Exception, KeyboardInterrupt) as exc:
                # Only known local errors can enter traces. API errors may contain response data.
                error = str(exc) if isinstance(exc, (GuardError, RuntimeError)) else type(exc).__name__
                fatal_api = error.startswith('DeepSeek HTTP ') and any('HTTP ' + str(code) + ':' in error for code in (400,401,402,403,404,422))
                trace.append({'state': 'replan' if recovery and attempt < 2 and not fatal_api and not isinstance(exc, KeyboardInterrupt) else 'failed', 'error': error, 'category': getattr(exc, 'category', 'guard' if isinstance(exc, GuardError) else 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'physical_or_execution')})
                if fatal_api or isinstance(exc, KeyboardInterrupt):
                    break
        trace.append({'state': 'done' if success else 'failed_terminal', 'step': env.steps})
        env.label = 'DONE physical oracle passed' if success else 'FAILED physical oracle'
        env.frame()
        return {'seed': seed, 'planner': planner.name, 'recovery': recovery,
                'fault': fault, 'success': success, 'steps': env.steps, 'lift_verified': env.lift_seen,
                'final_scene': env.scene(), 'trace': trace,
                'api_metrics': getattr(planner, 'metrics', []),
                'perception': 'simulator_ground_truth', 'control': 'scripted_skills'}
    finally:
        env.close()


