"""Simulated Intel RealSense D435 for MuJoCo.

The model must contain two cameras that form the stereo pair (default names
"rs_left" and "rs_right") and optionally an RGB camera ("rs_color").
Depth is aligned to the left imager, as on the real D435.

Three kinds of depth are available:
  depth_ideal()  : exact depth from the MuJoCo z-buffer (ground truth)
  depth_noisy()  : ideal depth + a D435-like error model (fast, used for RL)
  depth_stereo() : depth computed from the two IR images with OpenCV SGBM
                   (slow, but it is real stereo matching like in the camera)
"""
from dataclasses import dataclass

import cv2
import mujoco
import numpy as np


@dataclass
class RealSenseConfig:
    width: int = 424            # D435 supports 424x240 for depth
    height: int = 240
    baseline: float = 0.050     # distance between the IR imagers [m]
    min_depth: float = 0.28     # closer than this the D435 returns no depth [m]
    max_depth: float = 3.0      # beyond the ideal range we return no depth [m]
    subpixel_rms: float = 0.08  # stereo matching error in pixels (D435 spec order of magnitude)
    dropout: float = 0.02       # fraction of pixels with no depth (holes)
    min_texture: float = 2.0    # stereo: local contrast below this gives no depth (textureless areas)
    mount_height: float = 0.12  # camera height above the floor [m], used to remove the floor
    left_cam: str = "rs_left"
    right_cam: str = "rs_right"
    color_cam: str = "rs_color"


class SimRealSense:
    def __init__(self, model: mujoco.MjModel, cfg: RealSenseConfig = RealSenseConfig(), seed: int = 0):
        self.model = model
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.renderer = mujoco.Renderer(model, cfg.height, cfg.width)

        cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cfg.left_cam)
        fovy = np.deg2rad(model.cam_fovy[cam_id])
        # focal length in pixels, from the vertical field of view
        self.f_px = (cfg.height / 2) / np.tan(fovy / 2)
        self.hfov_deg = np.rad2deg(2 * np.arctan((cfg.width / 2) / self.f_px))

        # SGBM settings tuned for 424x240 images; numDisparities must be a multiple of 16
        # (tested against ground truth: about 83% coverage, about 2% of pixels with error above 10%)
        self.block = 5
        self.sgbm = cv2.StereoSGBM_create(
            minDisparity=0, numDisparities=64, blockSize=self.block,
            P1=8 * self.block ** 2, P2=32 * self.block ** 2, uniquenessRatio=10,
            speckleWindowSize=100, speckleRange=2, disp12MaxDiff=1,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)

    # ---------- raw images ----------
    def _rgb(self, data, cam):
        self.renderer.disable_depth_rendering()
        self.renderer.update_scene(data, camera=cam)
        return self.renderer.render().copy()

    def color(self, data):
        return self._rgb(data, self.cfg.color_cam)

    def ir_pair(self, data):
        """Grayscale left/right images, the input of a stereo camera."""
        left = cv2.cvtColor(self._rgb(data, self.cfg.left_cam), cv2.COLOR_RGB2GRAY)
        right = cv2.cvtColor(self._rgb(data, self.cfg.right_cam), cv2.COLOR_RGB2GRAY)
        return left, right

    # ---------- depth ----------
    def depth_ideal(self, data):
        """Planar depth (distance along the optical axis) in metres, like RealSense Z16."""
        self.renderer.enable_depth_rendering()
        self.renderer.update_scene(data, camera=self.cfg.left_cam)
        depth = self.renderer.render().copy()
        self.renderer.disable_depth_rendering()
        return depth

    def _apply_range(self, depth):
        depth = depth.copy()
        depth[(depth < self.cfg.min_depth) | (depth > self.cfg.max_depth) | ~np.isfinite(depth)] = 0.0
        return depth

    def depth_noisy(self, data):
        """Ideal depth + stereo error model.

        For a stereo camera depth error grows with the square of the distance:
            sigma_z = z^2 * sigma_disparity / (f * B)
        Invalid pixels (too close, too far, holes) are 0, as in the RealSense SDK.
        """
        z = self.depth_ideal(data)
        sigma = z ** 2 * self.cfg.subpixel_rms / (self.f_px * self.cfg.baseline)
        z = z + self.rng.normal(0.0, 1.0, z.shape) * sigma
        z = np.round(z, 3)                                   # 1 mm depth units
        z[self.rng.random(z.shape) < self.cfg.dropout] = 0.0  # holes
        return self._apply_range(z).astype(np.float32)

    def depth_stereo(self, data):
        """Depth from real stereo matching of the IR pair (SGBM): z = f * B / disparity."""
        left, right = self.ir_pair(data)
        disp = self.sgbm.compute(left, right).astype(np.float32) / 16.0
        # local contrast of the left image: no texture means no reliable match (like the D435 texture threshold)
        img = left.astype(np.float32)
        k = (self.block, self.block)
        contrast = np.sqrt(np.maximum(cv2.blur(img ** 2, k) - cv2.blur(img, k) ** 2, 0))
        depth = np.zeros_like(disp)
        valid = (disp > 0.5) & (contrast > self.cfg.min_texture)
        depth[valid] = self.f_px * self.cfg.baseline / disp[valid]
        return self._apply_range(depth)

    # ---------- features for a small (quantum) policy ----------
    def obstacle_mask(self, depth, min_height=0.04, max_height=0.6):
        """Pixels that belong to obstacles: valid depth and a 3D point above the floor.

        For pixel row v the point height relative to the camera is -(v - cy) * z / f
        (camera assumed level, flat floor). Points lower than min_height above the floor are the floor.
        """
        h = depth.shape[0]
        v = np.arange(h, dtype=np.float32)[:, None]
        height = self.cfg.mount_height - (v - (h - 1) / 2) * depth / self.f_px
        return (depth > 0) & (height > min_height) & (height < max_height)

    def sector_features(self, depth, n_sectors=3):
        """Distance to the nearest obstacle in n vertical image sectors, floor removed.

        Returns values in [0, 1] (0 = obstacle touching, 1 = nothing within max_depth),
        ordered left -> right as seen by the robot. These few numbers are the input
        of the (quantum) policy instead of the whole image.
        """
        mask = self.obstacle_mask(depth)
        feats = []
        for d_sec, m_sec in zip(np.array_split(depth, n_sectors, axis=1), np.array_split(mask, n_sectors, axis=1)):
            vals = d_sec[m_sec]
            d = np.percentile(vals, 5) if vals.size > 20 else self.cfg.max_depth  # robust minimum
            feats.append(min(d, self.cfg.max_depth) / self.cfg.max_depth)
        return np.array(feats, dtype=np.float32)
