"""Export synchronized third-person and wrist views of selected paired rollouts."""

import argparse
import csv
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from correction import CAMERAS, EPISODE_LIMIT, HOLD_STEPS, make_scene, reset_scene, run_policy
from diagnose_correction import cohorts, load_arm, load_trace_observer, read_eval, verify_rollout


CAMERA_SIZE = 256
PANEL_SIZE = (512, 384)
FPS = 20
CASE_ARMS = {"shared_fail": ("shared", "original"), "original_fail": ("original", "augmented"),
             "lost": ("original", "augmented"), "rescued": ("original", "augmented")}
MODEL_TITLES = {"shared": "Shared 10k", "original": "Original-only fine-tune",
                "augmented": "Correction fine-tune"}


class Panel:
    def __init__(self, env, arm, seed, episode):
        self.env = env
        self.title = f"{MODEL_TITLES[arm]}  |  {seed}/{episode:02}"
        self.heading = ImageFont.load_default(size=23)
        self.body = ImageFont.load_default(size=17)

    def render(self, row, status=""):
        frame = Image.new("RGB", PANEL_SIZE, "#101820")
        draw = ImageDraw.Draw(frame)
        draw.text((12, 6), self.title, fill="white", font=self.heading)
        for index, (camera, label) in enumerate(zip(CAMERAS, ("Third person", "Wrist"), strict=True)):
            start_x = index * CAMERA_SIZE
            image = self.env.sim.render(width=CAMERA_SIZE, height=CAMERA_SIZE, camera_name=camera)
            frame.paste(Image.fromarray(np.ascontiguousarray(image[::-1])), (start_x, 59))
            draw.text((start_x + 12, 35), label, fill="#AED8E9", font=self.body)
        step = row["step"]
        head = f"{step / FPS:4.2f} s   Step {step:3d}   Height {row['cube_above_table_mm']:5.1f} mm  (goal >40)"
        body = (f"Finger contact L {row['left_contact']} / R {row['right_contact']}   "
                f"Both pads {row['both_pads']}   Hold {row['hold_run_steps']}/{HOLD_STEPS}")
        draw.text((12, 321), head, fill="white", font=self.body)
        draw.text((12, 343), body, fill="white", font=self.body)
        color = "#8FE2AD" if row["hold_run_steps"] >= HOLD_STEPS else "#FFC693"
        draw.text((12, 363), status, fill=color, font=self.body)
        return frame.tobytes()


def render_arm(root, path, arm, case, saved):
    seed, episode = case
    env = make_scene(seed)
    writer = imageio_ffmpeg.write_frames(str(path), PANEL_SIZE, fps=FPS, codec="libx264", quality=8,
                                       macro_block_size=1)
    try:
        policy = load_arm(root, arm)
        for number in range(1, episode + 1):
            obs = reset_scene(env, seed, number, wide=True)
        verify_rollout(saved, env)
        trace, observe = load_trace_observer(env, obs)
        panel = Panel(env, arm, seed, episode)
        writer.send(None)
        table_height = env.model.mujoco_arena.table_offset[2]
        writer.send(panel.render(dict(step=0, cube_above_table_mm=(obs["cube_pos"][2] - table_height) * 1000,
                                      left_contact=0, right_contact=0, both_pads=0, hold_run_steps=0),
                                 "INITIAL STATE"))

        def capture(step, obs, action, reward, consecutive):
            observe(step, obs, action, reward, consecutive)
            writer.send(panel.render(trace[-1]))

        result, _, _ = run_policy(env, policy, obs, observe=capture)
        verify_rollout(saved, env, result)
        status = "HOLD SUCCESS  |  Final frame frozen" if result["hold_step"] else "TIMEOUT  |  Final frame frozen"
        ending = panel.render(trace[-1], status)
        for _ in range(EPISODE_LIMIT - trace[-1]["step"] + 12):
            writer.send(ending)
    finally:
        writer.close()
        env.close()


def parse_case(value):
    try:
        cohort, seed, episode = value.split(":")
        if cohort not in CASE_ARMS:
            raise ValueError
        return cohort, (int(seed), int(episode))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use COHORT:SEED:EPISODE") from exc


def render_cases(root, output, requested):
    saved = read_eval(root)
    groups = cohorts(saved)
    if any(case not in groups[cohort] for cohort, case in requested):
        raise ValueError("A requested replay does not belong to its specified cohort.")
    output.mkdir(parents=True, exist_ok=False)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    manifest = []
    for cohort, case in requested:
        seed, episode = case
        filename = f"{cohort}_{seed}_{episode:02}.mp4"
        arms = CASE_ARMS[cohort]
        with TemporaryDirectory(prefix="lift-replay-") as directory:
            inputs = []
            for arm in arms:
                path = Path(directory) / f"{arm}.mp4"
                render_arm(root, path, arm, case, saved[arm][case])
                inputs.extend(("-i", str(path)))
            subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", *inputs, "-filter_complex",
                            "hstack=inputs=2:shortest=1", "-c:v", "libx264", "-crf", "18",
                            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output / filename)],
                           check=True)
        manifest.append(dict(file=filename, cohort=cohort, seed=seed, episode=episode,
                             left_policy=arms[0], right_policy=arms[1],
                             left_hold_step=saved[arms[0]][case]["hold_step"],
                             right_hold_step=saved[arms[1]][case]["hold_step"]))
        print(filename, flush=True)
    with (output / "clips.csv").open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", type=parse_case, action="append", required=True)
    args = parser.parse_args()
    render_cases(args.result_directory.resolve(), args.output.resolve(), args.case)
