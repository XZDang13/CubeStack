import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, RigidObjectCollection, RigidObject
from isaaclab.envs import DirectRLEnv
from isaaclab.utils.math import (subtract_frame_transforms, quat_from_euler_xyz,
                                 euler_xyz_from_quat)

from .cube_stack_cfg import CubeStackCfg

class CubeStackEnv(DirectRLEnv):
    cfg:CubeStackCfg

    def __init__(self, cfg, render_mode = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

    def _setup_scene(self):
        self.green_cube = RigidObject(self.cfg.green_cube)
        self.red_cube = RigidObject(self.cfg.red_cube)

        self.scene.rigid_objects["green_cube"] = self.green_cube
        self.scene.rigid_objects["red_cube"] = self.red_cube

        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing

        self.terrain = self.cfg.terrain.class_type(self.cfg.terrain)

        self.scene.clone_environments(copy_from_source=False)
        # add lights
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    def _pre_physics_step(self, actions: dict[str, torch.Tensor]):
        pass
        '''
        # Read current root state [num_envs, 13]
        green_cube_state = self.green_cube.data.root_state_w  # shape: [num_envs, 13]
        
        # Extract current position [num_envs, 3]
        green_cube_pos = green_cube_state[:, :3]
        
        # Add offset to X-axis
        # Add offset to X-axis
        offset = torch.zeros_like(green_cube_pos)
        offset[:, 0] += 0.1
        new_green_cube_pos = green_cube_pos + offset

        # Extract current rotation [num_envs, 4]
        green_cube_rot = green_cube_state[:, 3:7]

        # Combine new pose [num_envs, 7]
        new_green_cube_pose = torch.cat([new_green_cube_pos, green_cube_rot], dim=-1)

        # Write updated pose
        self.green_cube.write_root_pose_to_sim(new_green_cube_pose)
        '''
        
    def _apply_action(self):
        green_cube_state = self.green_cube.data.root_state_w
        green_cube_pos = green_cube_state[:, :3]

    def _get_observations(self):
        
        green_cube_pos_b = self.green_cube.data.root_state_w[:, :3] - self.terrain.env_origins
        green_cube_quat_b = self.green_cube.data.root_state_w[:, 3:7]

        
        red_cube_pos_b = self.green_cube.data.root_state_w[:, :3] - self.terrain.env_origins
        red_cube_quat_b = self.green_cube.data.root_state_w[:, 3:7]

        return {"green_cube": (green_cube_pos_b, green_cube_quat_b),
                "red_cube": (red_cube_pos_b, red_cube_quat_b)}
    
    def _get_rewards(self) -> torch.Tensor:
        
        return 0

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        terminate = time_out.clone()

        return terminate, time_out
    
    def sample_cube_state(self, env_ids):
        sample_num = len(env_ids)
        
        green_cube_root_state = self.green_cube.data.default_root_state[env_ids]
        green_cube_root_state[:, :3] += self.terrain.env_origins[env_ids]

        red_cube_root_state = self.red_cube.data.default_root_state[env_ids]
        red_cube_root_state[:, :3] += self.terrain.env_origins[env_ids]

        offset_x = torch.empty(1, device=self.device).uniform_(-1.0, 1.0)
        offset_y = torch.empty(1, device=self.device).uniform_(-1.0, 1.0)

        euler_x = torch.empty(1, device=self.device).fill_(0.0)
        euler_y = torch.empty(1, device=self.device).fill_(0.0)
        euler_z = torch.empty(1, device=self.device).uniform_(-torch.pi/4, torch.pi/4)

        quat = quat_from_euler_xyz(euler_x, euler_y, euler_z)

        green_cube_root_state[env_ids, 0] += offset_x
        green_cube_root_state[env_ids, 0] += offset_y
        green_cube_root_state[:, 3:7] = quat

        red_cube_root_state[env_ids, 0] += offset_x
        red_cube_root_state[env_ids, 0] += offset_y
        red_cube_root_state[:, 3:7] = quat

        self.green_cube.write_root_state_to_sim(green_cube_root_state, env_ids)
        self.red_cube.write_root_state_to_sim(red_cube_root_state, env_ids)
    
    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self.green_cube._ALL_INDICES
        #self.robot.reset(env_ids)
        super()._reset_idx(env_ids)
        
        self.sample_cube_state(env_ids)
        
