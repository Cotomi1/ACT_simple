"""Execute external planar trajectories with the shared Panda Push-T controller."""

import numpy as np


def rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])


def command_path(tip, env, source_fps):
    bounded = np.clip(tip, env.ctrl.ws_lo, env.ctrl.ws_hi)
    distance = np.linalg.norm(np.diff(bounded, axis=0), axis=1)
    # Lengthen fast segments to respect the existing MuJoCo controller's speed limit.
    duration = np.maximum(1 / source_fps, distance / (env.ctrl.max_step * env.control_hz))
    source_times = np.r_[0.0, np.cumsum(duration)]
    count = int(np.ceil(source_times[-1] * env.control_hz))
    ticks = np.minimum(np.arange(1, count + 1) / env.control_hz, source_times[-1])
    targets = np.column_stack([np.interp(ticks, source_times, axis) for axis in bounded.T])
    return bounded[0], np.concatenate((targets, np.repeat(targets[-1:], env.hold_steps, axis=0)))


def verify_action_replay(env, state, initial_target, actions):
    from pusht.env import PushTEnv

    check = PushTEnv(
        scene_cfg=env.scene_cfg, collect_cfg=env.collect_cfg, xml=env.xml, model=env.model,
    )
    check.set_state(state, cmd_xy=initial_target)
    peak = check.observe()["coverage"]
    # Match the float32 absolute XY targets written by data.py at the native 50 Hz.
    for action in np.asarray(actions, dtype=np.float32):
        obs = check.step(action)
        peak = max(peak, obs["coverage"])
    return {"success": obs["success"], "peak_coverage": peak, "final_coverage": obs["coverage"]}


def record_replay(env, recorder, tip, block_pose, source_fps, *, note, seed=None, **metadata):
    initial_tip, commands = command_path(tip, env, source_fps)
    obs = env.reset(block_pose=block_pose, tip_xy=initial_tip)
    peak = obs["coverage"]
    if peak >= env.success_cov:
        return {"success": False, "reason": "initially_solved", "peak_coverage": peak, "final_coverage": peak}
    recorder.start(seed, obs["block_pose"], obs["tip_xy"], **metadata)
    for command in commands:
        state, before = env.get_state(), obs
        obs = env.step(command)
        recorder.record(state, before, command, mouse_down=False)
        peak = max(peak, obs["coverage"])
        if obs["success"]:
            break
    result = {"success": obs["success"], "peak_coverage": peak, "final_coverage": obs["coverage"]}
    if obs["success"]:
        verified = verify_action_replay(env, recorder.buf["state"][0], recorder.meta["init_cmd_xy"],
                                        recorder.buf["action_xy"])
        result["action_replay"] = verified
        if verified["success"]:
            result["file"] = recorder.save(True, note=note).name
            return result
        result.update(success=False, reason="float32_action_replay_failed")
    recorder.discard()
    return result
