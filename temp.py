"""
show frames with certain keys:
"""

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

INTERVENTION_KEY = "intervention"


def find_intervention_frames(
    dataset: LeRobotDataset, key: str = INTERVENTION_KEY
) -> np.ndarray:
    flags = dataset.hf_dataset.data.column(key).to_numpy()
    return np.flatnonzero(flags)


dataset = LeRobotDataset("dataset")
indices = find_intervention_frames(dataset)
episodes = dataset.hf_dataset.data.column("episode_index").to_numpy()

print(f"{len(indices)} of {dataset.num_frames} frames tagged")
for episode in np.unique(episodes[indices]):
    frames = indices[episodes[indices] == episode]
    print(f"episode {episode}: global indices {frames.min()}-{frames.max()}")






"""
dataset manipulation
"""

# import numpy as np, pandas as pd, matplotlib.pyplot as plt, glob, os

# root = os.path.expanduser("~/.cache/huggingface/lerobot/grahamwichhh/groot_HIL2_rollout_testing")
# path = '/home/csrobot/.cache/huggingface/lerobot/grahamwichhh/groot_HIL2_rollout_testing_20261112_140025/data/chunk-000/file-000.parquet'
# df = pd.read_parquet(path)

# print(df.columns.tolist()) # show column titles
# print(df.head())
# print("episodes in file:", df["episode_index"].unique())

# act = np.stack(df["action"].to_numpy())             # (T, 6) commanded
# state = np.stack(df["observation.state"].to_numpy())  # (T, 6) measured
# t = df["timestamp"].to_numpy()
# dt = np.diff(t).mean()

# act_vel = np.diff(act, axis=0) / dt                 # deg/s commanded
# state_vel = np.diff(state, axis=0) / dt             # deg/s measured
# act_jerk = np.abs(np.diff(act, n=2, axis=0)).mean(axis=0)  # per-joint roughness
# print("mean |2nd diff| of action per joint:", act_jerk)

# j = 0  # joint index to inspect
# fig, ax = plt.subplots(3, 1, sharex=True, figsize=(12, 8))
# ax[0].plot(t, act[:, j], label="action"); ax[0].plot(t, state[:, j], label="state"); ax[0].legend()
# ax[1].plot(t[1:], act_vel[:, j], label="action vel")
# ax[1].plot(t[1:], state_vel[:, j], label="state vel"); ax[1].legend()
# ax[2].plot(t, act[:, j] - state[:, j]); ax[2].set_ylabel("action - state")
# plt.show()
