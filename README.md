# Simulated Intel RealSense D435 on a wheeled robot (MuJoCo)

Part of the course project "Quantum Reinforcement Learning for a wheeled robot" (Quantum Computing and Machine Learning, Poznan University of Technology).

A differential-drive robot in MuJoCo carries a simulated RealSense D435: a stereo pair of IR imagers (50 mm baseline, about 87 deg horizontal FOV, 424x240) and an RGB camera. The camera gives three kinds of depth:

| Method | What it is | Time per frame |
|---|---|---|
| `depth_ideal()` | exact depth from the MuJoCo z-buffer (ground truth) | about 7 ms |
| `depth_noisy()` | ideal depth + D435 error model: noise growing with distance squared, 1 mm units, holes, valid range 0.28 to 3 m | about 7 ms |
| `depth_stereo()` | real stereo matching of the IR pair with OpenCV SGBM, z = f * B / disparity | about 50 ms |

`sector_features()` removes the floor (3D point height from depth and pixel row) and returns the distance to the nearest obstacle in a few image sectors. These few numbers, not the whole image, are the input of the small quantum policy.

![demo](realsense_demo.png)

## Run

```bash
pip install -r requirements.txt
python demo_realsense.py                    # Windows / desktop
MUJOCO_GL=egl python demo_realsense.py      # Linux without a display
```

The demo checks the camera and the robot and saves `realsense_demo.png`:

```
wall check: expected 0.837 m, ideal depth 0.837 m
drive check: after 2 s forward the robot is at x = 0.54 m
stereo vs ideal: median error 7 mm
nearest obstacle [m] (left, centre, right) from ideal  depth: [1.14 1.19 0.94]
nearest obstacle [m] (left, centre, right) from noisy  depth: [1.14 1.18 0.94]
nearest obstacle [m] (left, centre, right) from stereo depth: [1.1  1.2  0.96]
```

## Files

- `arena.xml` : robot (two driven wheels + caster), camera module, 6 m x 6 m arena, 3 movable obstacles, goal marker
- `realsense_sim.py` : `SimRealSense` class (images, depth, floor removal, sector features)
- `demo_realsense.py` : checks and the demo picture

## Notes

- Floor, walls and obstacles are textured on purpose: stereo matching needs texture, which the real D435 gets from its IR dot projector.
- `depth_noisy()` is fast enough for RL training; `depth_stereo()` is used to validate that the policy also works with real stereo depth.
- Obstacles and the goal are mocap bodies, so an environment can move them on every reset.
