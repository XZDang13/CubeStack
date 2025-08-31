import argparse

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Random agent for Isaac Lab environments.")
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium
import torch
import torch.optim as optim



from env.cube_stack_env import CubeStackEnv
from env.cube_stack_cfg import CubeStackCfg

def process_obs(obs):
    features = obs["policy"]
    return features

class Trainer:
    def __init__(self):
        cfg = CubeStackCfg()
        cfg.scene.num_envs = 10
        self.env = gymnasium.make("CubeStack-v0", cfg=cfg)

        self.env_nums, self.obs_dim = self.env.observation_space.shape

        self.action_dim = self.env.action_space.shape[1]
        self.device = self.env.unwrapped.device
    
    def rollout(self):

        obs_dict, info = self.env.reset()
        
        for i in range(10000):
            
            action = torch.zeros(100, 10)
            next_obs, reward, terminate, timeout, info = self.env.step(action)
            #print(next_obs)
            
            done = terminate | timeout

            obs = next_obs

def main():
    trainer = Trainer()

    trainer.rollout()

    trainer.env.close()

if __name__ == "__main__":
    main()
    simulation_app.close()