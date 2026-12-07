"""Versioned full-remaining-plan contract; no executable fallback policy."""
FULL_PLAN_VERSION = 'm1-full-remaining-v2'
FULL_PLAN_PROMPT = '''You are the skill-level planner for a physical Fetch tabletop task.
Return JSON only, with exactly this business schema: {"actions": [{"skill": "...", "object_id": "block"}]}.
Each response MUST contain the COMPLETE REMAINING skill sequence needed to finish the task from the CURRENT scene, not just the next skill. A prefix such as approach alone is NOT a complete answer.
Task: grasp block, physically lift it at least 0.06m, move to the tabletop goal, release it, and retreat home.
Allowed skills: approach, pick, lift, move_to_goal, release, home. No extra fields, coordinates, success claims or invented objects.
Complete initial-state JSON example (empty gripper, lift_verified=false):
{"actions":[{"skill":"approach","object_id":"block"},{"skill":"pick","object_id":"block"},{"skill":"lift","object_id":"block"},{"skill":"move_to_goal","object_id":"block"},{"skill":"release","object_id":"block"},{"skill":"home","object_id":"block"}]}
Interpret holding as CURRENT physical possession; lift_verified means a successful lift was observed earlier in this episode, not that the block is still held or still elevated.
If holding=true and lift_verified=false, do not approach or pick again; include lift, move_to_goal, release, home.
If holding=true and lift_verified=true, use the current positions and previous_error to choose the remaining sequence, normally move_to_goal, release, home; include lift again if the error/current height requires it.
If holding=false after a drop or failed grasp, reacquire with approach and pick, then lift, move_to_goal, release, home even if lift_verified=true from an earlier attempt.
If already released at the goal, use current positions and previous_error to avoid unnecessary regrasping; include any remaining retreat home.
Use previous_error to repair the failed task, and return every remaining skill in one response. Do not report completion yourself: only the independent physical Oracle decides success. All plans are schema-checked and guarded before physical execution.'''
