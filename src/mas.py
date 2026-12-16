import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# パラメータ
N = 1000
R = 3.0
alpha = 0.02
steps = 300

# 初期位置
rng = np.random.default_rng(0)
positions = rng.uniform(0, 10, (N, 2))

# 描画設定
fig, ax = plt.subplots()
ax.set_xlim(-1, 11)
ax.set_ylim(-1, 11)
ax.set_aspect("equal")

scatter = ax.scatter(positions[:, 0], positions[:, 1])

# MASの状態更新
def update(t):
    global positions

    new_positions = positions.copy()

    for i in range(N):

        # 他のエージェントとの相対位置
        diff = positions - positions[i]

        # 他のエージェントとの距離
        distance = np.linalg.norm(diff, axis=1)

        # 通信範囲内のエージェントを取得
        neighbors = (distance < R) & (distance > 0)

        # 近傍のエージェントに近づく
        movement = alpha * np.sum(
            diff[neighbors], axis=0
        )

        new_positions[i] += movement

    # 全エージェントの位置を更新
    positions = new_positions

    scatter.set_offsets(positions)
    ax.set_title(f"Step: {t}")

    return scatter,

ani = FuncAnimation(
    fig, update,
    frames=steps,
    interval=50,
    repeat=False
)

plt.show()