"""Checks and a picture of the simulated RealSense.

Run:  python demo_realsense.py
(on Linux without a display:  MUJOCO_GL=egl python demo_realsense.py)
"""
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from realsense_sim import SimRealSense


def set_pose(model, data, x, y, yaw_deg):
    data.qpos[:] = 0
    data.qvel[:] = 0
    yaw = np.deg2rad(yaw_deg)
    data.qpos[0:3] = [x, y, 0.05]
    data.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    mujoco.mj_forward(model, data)


def main():
    model = mujoco.MjModel.from_xml_path("arena.xml")
    data = mujoco.MjData(model)
    cam = SimRealSense(model)
    print(f"focal length: {cam.f_px:.1f} px, horizontal FOV: {cam.hfov_deg:.1f} deg (D435 depth: 87 deg)")

    # 1) Depth check: robot facing the east wall (inner face at x = 2.95 m)
    set_pose(model, data, 2.0, 1.5, 0)
    cam_x = data.cam_xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "rs_left")][0]
    expected = 2.95 - cam_x
    z = cam.depth_ideal(data)
    centre = z[z.shape[0] // 2 - 5:z.shape[0] // 2 + 5, z.shape[1] // 2 - 5:z.shape[1] // 2 + 5].mean()
    print(f"wall check: expected {expected:.3f} m, ideal depth {centre:.3f} m")

    # 2) Driving check: both wheels forward, then turn on the spot
    set_pose(model, data, 0, 0, 0)
    data.ctrl[:] = [8, 8]
    for _ in range(1000):                       # 2 s
        mujoco.mj_step(model, data)
    print(f"drive check: after 2 s forward the robot is at x = {data.qpos[0]:.2f} m, y = {data.qpos[1]:.3f} m")
    data.ctrl[:] = [-4, 4]
    for _ in range(500):                        # 1 s
        mujoco.mj_step(model, data)
    w, _, _, zq = data.qpos[3:7]
    print(f"turn check: yaw after 1 s turning left = {np.rad2deg(2 * np.arctan2(zq, w)):.0f} deg")

    # 3) Images from the start pose, looking at the obstacles
    set_pose(model, data, -0.3, 0.0, -10)
    rgb = cam.color(data)
    left, right = cam.ir_pair(data)
    z_ideal = cam.depth_ideal(data)
    t0 = time.perf_counter(); z_noisy = cam.depth_noisy(data); t_noisy = time.perf_counter() - t0
    t0 = time.perf_counter(); z_stereo = cam.depth_stereo(data); t_stereo = time.perf_counter() - t0

    ref = cam._apply_range(z_ideal)
    both = (z_stereo > 0) & (ref > 0)
    err = np.abs(z_stereo[both] - ref[both])
    print(f"stereo vs ideal: {100 * both.mean():.0f}% pixels valid, median error {1000 * np.median(err):.0f} mm, "
          f"90th percentile {1000 * np.percentile(err, 90):.0f} mm")
    print(f"time per frame: noisy depth {1000 * t_noisy:.1f} ms, stereo SGBM {1000 * t_stereo:.1f} ms")
    for name, z in (("ideal", ref), ("noisy", z_noisy), ("stereo", z_stereo)):
        f = cam.sector_features(z) * cam.cfg.max_depth
        print(f"nearest obstacle [m] (left, centre, right) from {name:6s} depth: {np.round(f, 2)}")

    # overview picture of the scene
    overview = mujoco.Renderer(model, 360, 480)
    overview.update_scene(data, camera="overview")
    top = overview.render()

    mask = cam.obstacle_mask(z_noisy)
    obstacles = np.where(mask, z_noisy, 0)

    cmap_depth = plt.get_cmap("turbo").copy()
    cmap_depth.set_bad("black")
    fig, ax = plt.subplots(2, 4, figsize=(16, 6.4))
    panels = [(top, "Scene (overview camera)", None), (rgb, "RGB camera", None),
              (left, "IR left", "gray"), (right, "IR right", "gray"),
              (ref, "Depth: ideal (z-buffer)", "depth"), (z_noisy, "Depth: D435 noise model", "depth"),
              (z_stereo, "Depth: stereo matching (SGBM)", "depth"), (obstacles, "Obstacles only (floor removed)", "depth")]
    for a, (img, title, cmap) in zip(ax.ravel(), panels):
        a.set_xticks([]); a.set_yticks([])
        if cmap == "depth":
            im = a.imshow(np.ma.masked_equal(img, 0), cmap=cmap_depth, vmin=0, vmax=cam.cfg.max_depth)
        else:
            a.imshow(img, cmap=cmap)
        a.set_title(title, fontsize=11)
    cbar = fig.colorbar(im, ax=ax[1, :], fraction=0.02, pad=0.01)
    cbar.set_label("depth [m], black = no depth")
    fig.suptitle("Simulated Intel RealSense D435 on a wheeled robot in MuJoCo", fontsize=13)
    fig.savefig("realsense_demo.png", dpi=110)
    print("saved realsense_demo.png")


if __name__ == "__main__":
    main()
