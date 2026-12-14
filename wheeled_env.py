import mujoco
import gymnasium
from gymnasium import spaces
import numpy as np
import mujoco.viewer
import time

LEFT, STRAIGHT, RIGHT = 0, 1, 2
ACTION_NAMES = ["LEFT", "STRAIGHT", "RIGHT"]

def heuristic_policy(obs):
    dist, s, c = obs
    if c > 0 and abs(s) < 0.2:
        action = STRAIGHT
    elif s >= 0:
        action = LEFT
    else:
        action = RIGHT
    return action

def run_episode(env, policy, seed, verbose=False, viewer=None):
    obs, _ = env.reset(seed=seed)
    total_reward = 0
    for i in range(env.max_steps):
        action = policy(obs)
        obs, r, terminated, truncated, _ = env.step(action)
        if viewer is not None:
            viewer.sync()
            time.sleep(0.05)
        total_reward += r
        if verbose:
            heading = np.degrees(np.arctan2(obs[1], obs[2]))
            print(i, ACTION_NAMES[action], obs.round(2), round(r, 3), round(heading))
        if terminated or truncated:
            break
    return terminated, env.steps, total_reward

class WheeledGoalEnv(gymnasium.Env):

    def __init__(self):
        self.model = mujoco.MjModel.from_xml_path("arena.xml")
        self.data = mujoco.MjData(self.model)
        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Box(low=np.array([0, -1, -1], dtype=np.float32),
                                            high=np.array([8.5, 1, 1], dtype=np.float32),
                                            dtype=np.float32)
        self.goal_id = self.model.body("goal").mocapid[0]
        self.frame_skip = 50
        self.max_steps = 400
        self.obstacle_ids = [self.model.body(f"obs{i}").mocapid[0] for i in range(3)]
        self.goal_clearance = 0.35
        
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        yaw = self.np_random.uniform(-np.pi, np.pi)
        self.data.qpos[0:3] = [0, 0, 0.05]
        self.data.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        while True:
            d = self.np_random.uniform(1.0, 2.5)
            phi = self.np_random.uniform(-np.pi, np.pi)
            gx, gy = d * np.cos(phi), d * np.sin(phi)
            if self._goal_is_free(gx, gy):
                break
        self.data.mocap_pos[self.goal_id] = [gx, gy, 0.01]
        mujoco.mj_forward(self.model, self.data)
        self.steps = 0
        obs = self._get_obs()
        self.prev_dist = obs[0]
        return obs, {}

    def _get_obs(self):
        x, y = self.data.qpos[0], self.data.qpos[1]
        w, qx, qy, qz = self.data.qpos[3:7]
        yaw = 2 * np.arctan2(qz, w)
        gx, gy = self.data.mocap_pos[self.goal_id][:2]
        dx, dy = gx - x, gy - y
        dist = np.hypot(dx, dy)
        goal_angle = np.arctan2(dy, dx)
        heading_error = goal_angle - yaw
        return np.array([dist, np.sin(heading_error), np.cos(heading_error)], dtype=np.float32)

    def _goal_is_free(self, gx, gy):
        for obs_id in self.obstacle_ids:
            obs_pos = self.data.mocap_pos[obs_id]
            if np.hypot(gx - obs_pos[0], gy - obs_pos[1]) < self.goal_clearance:
                return False
        return True

    def step(self, action):
        if action == LEFT:
            self.data.ctrl[0] = -5.0
            self.data.ctrl[1] = 5.0
        elif action == STRAIGHT:
            self.data.ctrl[0] = 10.0
            self.data.ctrl[1] = 10.0
        elif action == RIGHT:
            self.data.ctrl[0] = 5.0
            self.data.ctrl[1] = -5.0
    
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
        self.steps += 1
        obs = self._get_obs()
        reward = (self.prev_dist - obs[0]) * 10
        self.prev_dist = obs[0]
        terminated = bool(obs[0] < 0.15)
        if terminated:
            reward += 10
        truncated = self.steps >= self.max_steps
        return obs, float(reward), terminated, truncated, {}




if __name__ == "__main__":
    env = WheeledGoalEnv()

    successses = 0
    steps_list = []
    failed_seeds = []
    for seed in range(100):
        success, steps, total_reward = run_episode(env, heuristic_policy, seed=seed, verbose=False)
        if success:
            successses += 1
            steps_list.append(steps)
        else:
            failed_seeds.append(seed)
    print(f"Success rate: {successses}/100")
    print(f"Mean steps (successful episodes): {np.mean(steps_list):.1f}")
    print(f"Failed seeds: {failed_seeds}")
    seed = failed_seeds[0] if failed_seeds else 0
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        run_episode(env, heuristic_policy, seed=seed, verbose=True, viewer=viewer)
        while viewer.is_running():
            time.sleep(0.01)