"""Re-plan planar pushes using the block state in the target MuJoCo scene."""

import heapq

import numpy as np

from retarget import rotation


TIP_RADIUS = 0.008
APPROACH_GAP = 0.021
ANGLE_WEIGHT = 0.065


def pose_distance(pose, target):
    dx, dy, yaw = pose - target
    return float(np.linalg.norm([dx, dy, ANGLE_WEIGHT * wrap(yaw)]))


def wrap(yaw):
    return (yaw + np.pi) % (2 * np.pi) - np.pi


def transit(start, stop, outline, low, high):
    from shapely.geometry import LineString, Point
    from shapely.ops import nearest_points

    # Route the stick centre around the block, allowing for tracking lag at corners.
    obstacle = outline.buffer(0.016, join_style=2)
    interior = obstacle.buffer(-0.0001)
    prefix = []
    if interior.contains(Point(start)):
        escape = np.asarray(nearest_points(obstacle.boundary, Point(start))[0].coords[0])
        prefix.append(escape)
        start = escape
    if interior.contains(Point(stop)) or np.any(start < low) or np.any(start > high):
        return None
    if not interior.intersects(LineString([start, stop])):
        return [*prefix, stop]

    corners = np.asarray(obstacle.exterior.coords)[:-1]
    nodes = np.vstack((start, stop, corners[np.all((corners >= low) & (corners <= high), axis=1)]))
    queue = [(0.0, 0, ())]
    seen = set()
    while queue:
        distance, i, path = heapq.heappop(queue)
        if i in seen:
            continue
        if i == 1:
            return [*prefix, *(nodes[j] for j in path)]
        seen.add(i)
        for j, node in enumerate(nodes):
            if j not in seen and not interior.intersects(LineString([nodes[i], node])):
                heapq.heappush(queue, (distance + np.linalg.norm(node - nodes[i]), j, (*path, j)))
    return None


def sample_contacts(shape):
    from shapely.geometry.polygon import orient

    vertices = np.asarray(orient(shape.local_polygon()).exterior.coords)
    edges = np.diff(vertices, axis=0)
    normals = edges[:, [1, 0]] * [-1, 1] / np.linalg.norm(edges, axis=1)[:, None]
    fractions = np.array([0.23, 0.5, 0.77])
    contact = (vertices[:-1, None, :] + edges[:, None, :] * fractions[None, :, None]).reshape(-1, 2)
    return contact, normals.repeat(len(fractions), axis=0)


def proposed_pushes(pose, target, contacts, normals):
    basis = rotation(pose[2])
    arms = contacts @ basis.T
    inward = normals @ basis.T
    contact = arms + pose[:2]
    # A normal push away from the centroid rotates the block as well as translating it.
    moment = arms[:, 0] * inward[:, 1] - arms[:, 1] * inward[:, 0]
    motion = np.c_[inward, moment / ANGLE_WEIGHT**2] / (1 + (moment / ANGLE_WEIGHT)**2)[:, None]
    residual = target - pose
    residual[2] = wrap(residual[2])
    distance = pose_distance(pose, target)
    length = np.clip(distance * 0.8, 0.004, 0.038)
    lengths = length * np.array([1.0, 0.55, 0.3])
    errors = (residual - motion[:, None, :] * lengths[:, None]) * [1, 1, ANGLE_WEIGHT]
    score = np.linalg.norm(errors, axis=2)
    for index in np.argsort(score.min(axis=1)):
        for j in np.argsort(score[index])[:2]:
            unit = inward[index]
            start = contact[index] - unit * APPROACH_GAP
            finish = contact[index] + unit * (lengths[j] - TIP_RADIUS)
            yield start, finish


def waypoints(start, path, step):
    """Stay within the actuator's step limit so the exported float32 target is the command."""
    commands = []
    for index, end in enumerate(path):
        count = max(1, int(np.ceil(np.linalg.norm(end - start) / step)))
        commands.extend(np.linspace(start, end, count + 1)[1:])
        commands.extend([end] * (8 if index == len(path) - 1 else 3))
        start = end
    return np.asarray(commands, dtype=np.float32)


class PushPlanner:
    def __init__(self, env):
        from pusht.env import PushTEnv

        self.env = env
        self.trial = PushTEnv(scene_cfg=env.scene_cfg, collect_cfg=env.collect_cfg, xml=env.xml, model=env.model)
        self.contacts, self.normals = sample_contacts(env.shape)

    def choose(self, obs, target, tried=8):
        import mujoco

        env, trial = self.env, self.trial
        pose = obs["block_pose"]
        state = env.get_state()
        initial = env.ctrl.cmd_xy.copy()
        low, high = env.ctrl.ws_lo + 0.001, env.ctrl.ws_hi - 0.001
        outline = env.shape.polygon(*pose)
        distance = pose_distance(pose, target)
        enough = distance - min(0.014, 0.20 * distance)
        best = None
        attempts = 0
        for start, stop in proposed_pushes(pose, target, self.contacts, self.normals):
            if np.any(np.minimum(start, stop) < low) or np.any(np.maximum(start, stop) > high):
                continue
            route = transit(initial, start, outline, low, high)
            if route is None:
                continue
            commands = waypoints(initial, [*route, stop], 0.93 * env.ctrl.max_step)
            trial.set_state(state, cmd_xy=initial)
            # Score the settled pose only. Trial branches never contribute data.
            for cmd in commands:
                trial.ctrl.command(cmd)
                trial.data.ctrl[:] = trial.ctrl.q_des
                mujoco.mj_step(trial.model, trial.data, nstep=trial.n_substeps)
            cost = pose_distance(trial.block_pose(), target)
            if cost < distance - 0.00025 and trial.block_tilt() < 0.2:
                if cost < enough:
                    return commands
                distance, best = cost, commands
            attempts += 1
            if attempts == tried:
                break
        return best
