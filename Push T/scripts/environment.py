"""Use the original Panda + MuJoCo scene and camera stored with each demonstration."""

import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data"
PANDA_SOURCE = ROOT / "Panda-MuJoCo-PushT"
PANDA_RECORDINGS = DATA_ROOT / "panda_mujoco"
PANDA_EXAMPLE = PANDA_SOURCE / "examples" / "episode_000000.hdf5"
FPS = 50
PUSHT_METADATA = "pusht.json"
CAMERA = "overhead"
IMAGE_SIZE = 96
IMAGE_KEY = f"observation.images.{CAMERA}"
STATE_KEY = "observation.state"


def use_source(root):
    root = root.resolve()
    if not (root / "pusht" / "env.py").is_file():
        raise ValueError(f"Pass the upstream Panda Push-T checkout via --source: {root}")
    if sys.platform == "win32":
        # Upstream defaults to EGL, which the MuJoCo wheel supports on Linux.
        os.environ.setdefault("MUJOCO_GL", "glfw")
        os.environ.setdefault("PYOPENGL_PLATFORM", "win32")
    sys.path.insert(0, str(root))


def make_environment(episode, *, camera=CAMERA, camera_config=None):
    import mujoco
    import yaml

    from pusht.env import PushTEnv
    from pusht.render import CameraRenderer

    saved_version = episode["attrs"]["mujoco_version"]
    if saved_version != mujoco.__version__:
        raise ValueError(f"Recording needs MuJoCo {saved_version}; found {mujoco.__version__}. "
                         "Use the separate Push-T environment.")
    if camera_config is None:
        camera_config = yaml.safe_load(episode["cameras_yaml"])["cameras"][camera]
    cameras = {camera: camera_config}
    env = PushTEnv(
        scene_cfg=yaml.safe_load(episode["scene_yaml"]),
        collect_cfg=yaml.safe_load(episode["collect_yaml"]),
        cameras=cameras,
        xml=episode["physics_xml"],
    )
    if (episode["attrs"]["state_spec"] != int(mujoco.mjtState.mjSTATE_INTEGRATION)
            or episode["state"].shape[1] != env.state_size):
        raise ValueError(f"MuJoCo state does not match the recorded scene: {episode['path']}")
    return env, CameraRenderer(env.model, cameras)


def policy_observation(env, renderer, tip_xy, *, camera=CAMERA):
    import numpy as np

    return {
        IMAGE_KEY: renderer.render(env.data, camera, (IMAGE_SIZE, IMAGE_SIZE)),
        STATE_KEY: np.asarray(tip_xy, dtype=np.float32),
    }


def controls_per_action(control_hz, fps=FPS):
    if type(fps) is not int or fps < 1:
        raise ValueError("The action frequency must be a positive integer")
    stride = float(control_hz) / fps
    if stride < 1 or not stride.is_integer():
        raise ValueError(f"Control rate {control_hz:g} Hz must be a multiple of {fps} Hz")
    return int(stride)


def interval_targets(actions, stride):
    import numpy as np

    starts = np.arange(0, len(actions), stride)
    ends = np.minimum(starts + stride - 1, len(actions) - 1)
    return actions[ends].astype(np.float32)
