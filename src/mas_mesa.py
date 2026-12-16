"""MAS aggregation: Mesa 3.x + NumPy + Matplotlib."""
import numpy as np
import mesa
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle

# 実験条件（Mesa版と同じ）
N = 100
SIZE = 10.0
R = 2.0
ALPHA = 0.08
STEPS = 200
SEED = 0
INTERVAL = 60  # milliseconds


class Agent(mesa.Agent):
    def __init__(self, model, position):
        super().__init__(model)  # Mesaに自動登録される
        self.position = np.array(position, dtype=float)
        self.next_position = self.position.copy()

    def decide(self):
        """観測範囲内にいる他者の平均位置に少し近づく。"""
        neighbors = [other.position for other in self.model.agents
                     if other is not self
                     and np.linalg.norm(other.position - self.position) < R]
        self.next_position = self.position.copy()
        if neighbors:
            center = np.mean(neighbors, axis=0)
            self.next_position += ALPHA * (center - self.position)

    def advance(self):
        """判断した次の位置に移動する。"""
        self.position = self.next_position.copy()


class Model(mesa.Model):
    def __init__(self):
        super().__init__(seed=SEED)
        rng = np.random.default_rng(SEED)
        for p in rng.uniform(0, SIZE, (N, 2)):
            Agent(self, p)

    def step(self):
        # 全員が判断を終えてから移動する（同期更新）
        self.agents.do("decide")
        self.agents.do("advance")

    def positions(self):
        return np.array([agent.position for agent in self.agents])


def simulate():
    """初期状態からの全位置を記録する。"""
    model = Model()
    history = [model.positions()]
    for _ in range(STEPS):
        model.step()
        history.append(model.positions())
    return np.array(history)


def animate(history):
    """計算結果を順に描画する。Spaceキーで一時停止・再開。"""
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.set(xlim=(0, SIZE), ylim=(0, SIZE), xlabel='x', ylabel='y')
    ax.set_aspect('equal')
    ax.grid(alpha=0.2)
    ax.set_title('MAS aggregation | Mesa')

    links = LineCollection([], colors='gray', alpha=0.25, linewidths=0.8)
    ax.add_collection(links)
    dots = ax.scatter([], [], s=40, label='Agents', zorder=3)
    focus = ax.scatter([], [], s=80, color='tab:orange', label='Agent 0', zorder=4)
    radius = Circle((0, 0), R, fill=False, linestyle='--', color='tab:orange')
    ax.add_patch(radius)
    info = ax.text(0.02, 0.98, '', transform=ax.transAxes, va='top',
                   bbox=dict(facecolor='white', alpha=0.85, edgecolor='none'))
    ax.legend(loc='lower right')
    fig.text(0.5, 0.025, 'Space: pause / resume | animation repeats', ha='center')

    def draw(t):
        p = history[t]
        d = np.linalg.norm(p[:, None, :] - p[None, :, :], axis=2)
        i, j = np.where(np.triu(d < R, k=1))
        links.set_segments(np.stack([p[i], p[j]], axis=1))
        dots.set_offsets(p)
        focus.set_offsets(p[:1])
        radius.center = tuple(p[0])
        info.set_text(f'Step: {t:3d} / {STEPS}\nR = {R:g} | alpha = {ALPHA:g}')
        return dots, focus, links, radius, info

    animation = FuncAnimation(fig, draw, frames=len(history), init_func=lambda: draw(0),
                              interval=INTERVAL, blit=False, repeat=True, repeat_delay=1200)
    paused = False

    def on_key(event):
        nonlocal paused
        if event.key == ' ':
            if paused:
                animation.resume()
            else:
                animation.pause()
            paused = not paused

    fig.canvas.mpl_connect('key_press_event', on_key)
    return animation


if __name__ == '__main__':
    history = simulate()
    animation = animate(history)
    plt.show()
