# MuJoCo Control Scripts (`mjctrl`-style) for WISERLI-ATAL-C1.1

Task-space control scripts inspired by [kevinzakka/mjctrl](https://github.com/kevinzakka/mjctrl), adapted for the 6-DOF **WISERLI-ATAL-C1.1** robot arm both **with** (`scene_2f85.xml`, controlling `pinch` TCP) and **without** (`scene.xml`, controlling `attachment_site`) the Robotiq 2F-85 gripper.

## Scripts

| Script | Controller | Default Mode |
| --- | --- | --- |
| `diffik.py` | Damped least-squares Differential IK | Circular trajectory (`--mode circle`) |
| `diffik_nullspace.py` | Differential IK + nullspace posture control toward `home` | Draggable mocap target (`--mode mocap`) |
| `opspace.py` | Operational Space Control (Cartesian impedance torque control + gravity/Coriolis comp) | Draggable mocap target (`--mode mocap`) |
| `pick_and_place_diffik.py` | Autonomous DiffIK + Robotiq 2F-85 pick-and-place state machine | Picks & places `grasp_cube` |
| `factory_battery_sorting.py` | Cluttered continuous conveyor + overhead RGB-D DiffIK sorting cell | Overhead RGB-D vision + live Mask HUD + continuous moving-belt tracking by default (`--no-vision` / `--no-hud` to disable) |
| `overhead_battery_detector.py` | Overhead RGB-D detection, segmentation & grasp pose estimator | Segments batteries/garbage from `vision_overhead`, displays live/interactive Annotated+Mask+Depth HUD (`--no-show` to suppress) |
| `generate_factory_assets.py` | Procedural UV-mapped `.obj` & `.png` generator for batteries, garbage debris & signage | Regenerates `mujoco/assets/factory/` |

## Usage

```bash
# 1. Differential IK circular tracking (with Robotiq 2F-85 gripper)
python mujoco/scripts/diffik.py

# 2. Differential IK tracking the draggable red mocap box (double-click box, Ctrl + drag)
python mujoco/scripts/diffik.py --mode mocap

# 3. Nullspace Differential IK (with gripper, or add --no-gripper for bare arm)
python mujoco/scripts/diffik_nullspace.py
python mujoco/scripts/diffik_nullspace.py --no-gripper

# 4. Operational Space Control (Cartesian impedance torque control)
python mujoco/scripts/opspace.py
python mujoco/scripts/opspace.py --mode circle

# 5. Autonomous Pick-and-Place with Robotiq 2F-85
python mujoco/scripts/pick_and_place_diffik.py

# 6. Factory Cluttered Battery-from-Garbage Sorting Workcell (overhead RGB-D + live HUD by default)
~/venv/bin/python mujoco/scripts/factory_battery_sorting.py
~/venv/bin/python mujoco/scripts/factory_battery_sorting.py --randomize --seed 123 --vision-dir /tmp/vision_live
~/venv/bin/python mujoco/scripts/factory_battery_sorting.py --randomize --loop
~/venv/bin/python mujoco/scripts/factory_battery_sorting.py --no-vision   # legacy oracle baseline
~/venv/bin/python mujoco/scripts/factory_battery_sorting.py --headless    # default --max-seconds 165

# 7. Standalone Overhead RGB-D Battery Detection, Segmentation & Grasp Pose Evaluation
~/venv/bin/python mujoco/scripts/overhead_battery_detector.py
~/venv/bin/python mujoco/scripts/overhead_battery_detector.py --randomize --seed 123 --eval --out-dir /tmp/vision_rand
```

### Interactive Mocap Target Tip
In `mujoco.viewer`, **double-click** the translucent red `target` cube, then hold **`Ctrl` + Right-drag** to translate it or **`Ctrl` + Left-drag** to rotate it in 3D space.
