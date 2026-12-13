import mujoco
import gymnasium
from gymnasium import spaces
import numpy as np
LEFT, STRAIGHT, RIGHT = 0, 1, 2

def heuristic_policy(obs):
    dist, s, c = obs
    if c > 0 and abs(s) < 0.2:
        action = STRAIGHT
    elif s >= 0:
        action = LEFT
    else:
        action = RIGHT
    return action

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

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        yaw = self.np_random.uniform(-np.pi, np.pi)
        d = self.np_random.uniform(1.0, 2.5)
        phi = self.np_random.uniform(-np.pi, np.pi)
        self.data.qpos[0:3] = [0, 0, 0.05]
        self.data.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self.data.mocap_pos[self.goal_id] = [d * np.cos(phi), d * np.sin(phi), 0.01]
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
    obs, info = env.reset(seed=0)
    print(obs)

    for i in range(30):
        obs, r, terminated, truncated, _ = env.step(1)
        heading = np.degrees(np.arctan2(obs[1], obs[2]))
        print(i ,obs.round(2), round(r, 3), heading)

    successses = 0
    for ep in range(100):
        obs, _ = env.reset(seed=ep)
        for i in range(400):
            action = heuristic_policy(obs)
            obs, r, terminated, truncated, _ = env.step(action)
            if terminated:
                successses += 1
                break
    print(f"Success rate: {successses}/100 = {successses/100:.2f}")