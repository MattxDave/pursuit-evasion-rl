import numpy as np
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.multi_config import get_default_multi_config
from src.multi_environment import MultiAgentPursuitEnv


"""Quick sanity check for the multi-agent environment."""


def main():
    config = get_default_multi_config()
    env = MultiAgentPursuitEnv(config, train_pursuers=True, train_evaders=True)

    print('=== Environment Specs ===')
    print(f'Pursuer obs shape: {env.pursuer_observation_space.shape}')
    print(f'Evader obs shape: {env.evader_observation_space.shape}')
    print(f'Pursuer action shape: {env.pursuer_action_space.shape}')
    print(f'Evader action shape: {env.evader_action_space.shape}')

    obs, info = env.reset()
    print(f"\nPursuer obs actual: {obs['pursuers'].shape}")
    print(f"Evader obs actual: {obs['evaders'].shape}")

    action = {
        'pursuers': np.random.uniform(0, 1, (env.num_pursuers, 2)).astype(np.float32),
        'evaders': np.random.uniform(0, 1, (env.num_evaders, 3)).astype(np.float32),
    }
    obs, rewards, term, trunc, info = env.step(action)
    print(f"\nStep successful!")
    print(f"Pursuer rewards: {rewards['pursuers']}")
    print(f"Evader rewards: {rewards['evaders']}")
    print(f"Evader roles: {info['evader_roles']}")

    for _ in range(50):
        action = {
            'pursuers': np.random.uniform(0, 1, (env.num_pursuers, 2)).astype(np.float32),
            'evaders': np.random.uniform(0, 1, (env.num_evaders, 3)).astype(np.float32),
        }
        obs, rewards, term, trunc, info = env.step(action)
        if term or trunc:
            print(f"\nEpisode ended at step {info['step']}")
            print(f"Terminated: {term}, Truncated: {trunc}")
            break

    env.close()
    print('\n=== All checks passed! ===')


if __name__ == '__main__':
    main()
