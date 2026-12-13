"""
RoboGames 2027 - School practice script (MuJoCo + Python)

A simple robot drives to a green target zone while avoiding randomly
placed boxes, using only distance (rangefinder) sensors.

IMPORTANT: This is NOT the official RoboGames task or API. The real task
is revealed on 23 Dec 2026. Use this to learn the basics:
  1. building a MuJoCo world,  2. reading sensors,  3. writing a controller.

Setup:   pip install mujoco numpy matplotlib
Run:     python robogames_practice.py            (random world, saves a PNG)
         python robogames_practice.py --seed 7   (repeat the same world)
         python robogames_practice.py --view     (live window, needs a desktop)
"""
import argparse
import math
import numpy as np
import mujoco

# ---------------------------------------------------------------- settings
ARENA = 3.0                 # arena is a square from -ARENA to +ARENA metres
START = np.array([-2.5, -2.5])
TARGET = np.array([2.3, 2.3])
TARGET_RADIUS = 0.35
N_BOXES = 8
MAX_TIME = 60.0             # seconds
MAX_SPEED = 0.6             # m/s
SENSOR_ANGLES_DEG = [-75, -45, -20, 0, 20, 45, 75]   # left to right
SENSOR_RANGE = 1.5          # metres


# ------------------------------------------------------------- build world
def make_boxes(rng):
    """Random boxes that stay away from the start and the target."""
    boxes = []
    while len(boxes) < N_BOXES:
        p = rng.uniform(-ARENA + 0.6, ARENA - 0.6, 2)
        if np.linalg.norm(p - START) < 1.0 or np.linalg.norm(p - TARGET) < 1.0:
            continue
        if any(np.linalg.norm(p - q) < 0.9 for q in boxes):
            continue
        boxes.append(p)
    return boxes


def build_xml(boxes):
    sensors = ""
    for i, a in enumerate(SENSOR_ANGLES_DEG):
        r = math.radians(a)
        # rangefinders look along the site's z-axis, so point z along (cos, sin, 0)
        sensors += (f'<site name="s{i}" pos="0.12 0 0.1" '
                    f'zaxis="{math.cos(r):.4f} {math.sin(r):.4f} 0" size="0.01"/>\n')
    box_xml = "".join(
        f'<geom name="box{i}" type="box" size="0.25 0.25 0.3" '
        f'pos="{x:.3f} {y:.3f} 0.3" rgba="0.8 0.3 0.2 1"/>\n'
        for i, (x, y) in enumerate(boxes))
    walls = ""
    for n, (px, py, sx, sy) in {"n": (0, ARENA, ARENA, .05), "s": (0, -ARENA, ARENA, .05),
                                "e": (ARENA, 0, .05, ARENA), "w": (-ARENA, 0, .05, ARENA)}.items():
        walls += (f'<geom name="wall_{n}" type="box" size="{sx} {sy} 0.3" '
                  f'pos="{px} {py} 0.3" rgba="0.4 0.4 0.4 1"/>\n')
    sensor_tags = "".join(f'<rangefinder name="r{i}" site="s{i}" cutoff="{SENSOR_RANGE}"/>'
                          for i in range(len(SENSOR_ANGLES_DEG)))
    return f"""
<mujoco>
  <option timestep="0.01" gravity="0 0 -9.81"/>
  <worldbody>
    <light pos="0 0 6" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="{ARENA} {ARENA} 0.1" rgba="0.9 0.9 0.9 1"/>
    <geom name="target" type="cylinder" size="{TARGET_RADIUS} 0.005"
          pos="{TARGET[0]} {TARGET[1]} 0.005" rgba="0.1 0.8 0.2 1" contype="0" conaffinity="0"/>
    {walls}
    {box_xml}
    <body name="robot" pos="{START[0]} {START[1]} 0.12">
      <joint name="jx" type="slide" axis="1 0 0"/>
      <joint name="jy" type="slide" axis="0 1 0"/>
      <joint name="jyaw" type="hinge" axis="0 0 1"/>
      <geom name="chassis" type="box" size="0.12 0.1 0.08" mass="1" rgba="0.2 0.4 0.9 1"/>
      {sensors}
    </body>
  </worldbody>
  <sensor>{sensor_tags}</sensor>
</mujoco>"""


# -------------------------------------------------------------- controller
def read_distances(data):
    """Range sensors return -1 when nothing is hit; treat that as 'max range'."""
    d = np.array(data.sensordata[:len(SENSOR_ANGLES_DEG)], dtype=float)
    d[d < 0] = SENSOR_RANGE
    return d


def controller(x, y, yaw, dists):
    """
    Return (forward_speed, turn_rate).  THIS is the part to improve!
    Idea: steer toward the target, but push away from close obstacles.
    """
    # 1) heading toward the target
    to_goal = math.atan2(TARGET[1] - y, TARGET[0] - x)
    err = math.atan2(math.sin(to_goal - yaw), math.cos(to_goal - yaw))  # wrap to [-pi, pi]
    turn = 1.8 * err

    # 2) obstacle repulsion: sensors on the left (negative angle) push right, and vice versa
    repel = 0.0
    for a_deg, d in zip(SENSOR_ANGLES_DEG, dists):
        closeness = max(0.0, (SENSOR_RANGE - d) / SENSOR_RANGE)   # 0 far ... 1 touching
        side = -math.copysign(1.0, a_deg) if a_deg != 0 else 1.0
        repel += side * closeness ** 2 * (2.5 if abs(a_deg) <= 45 else 1.2)
    turn += 3.0 * repel

    # 3) slow down when something is in front
    front = min(dists[2], dists[3], dists[4])
    speed = MAX_SPEED * min(1.0, max(0.15, (front - 0.25) / 0.8))
    if abs(err) > 1.2:               # facing the wrong way: turn first
        speed *= 0.3
    return speed, float(np.clip(turn, -2.5, 2.5))


# --------------------------------------------------------------- simulation
def run(seed, view=False):
    rng = np.random.default_rng(seed)
    boxes = make_boxes(rng)
    model = mujoco.MjModel.from_xml_string(build_xml(boxes))
    data = mujoco.MjData(model)
    chassis = model.geom("chassis").id
    floor = model.geom("floor").id

    path, collisions, in_contact = [], 0, False
    reached, t_done = False, MAX_TIME

    def step_once():
        nonlocal collisions, in_contact, reached, t_done
        mujoco.mj_forward(model, data)
        x, y, yaw = data.qpos[0] + START[0], data.qpos[1] + START[1], data.qpos[2]
        speed, turn = controller(x, y, yaw, read_distances(data))
        data.qvel[0] = speed * math.cos(yaw)      # drive "forward" in the robot's heading
        data.qvel[1] = speed * math.sin(yaw)
        data.qvel[2] = turn
        mujoco.mj_step(model, data)

        # count a collision each time the chassis newly touches a box or wall
        touching = any(
            (c.geom1 == chassis or c.geom2 == chassis) and floor not in (c.geom1, c.geom2)
            for c in data.contact[:data.ncon])
        if touching and not in_contact:
            collisions += 1
        in_contact = touching
        path.append((x, y))
        if np.linalg.norm([x, y] - TARGET) < TARGET_RADIUS and not reached:
            reached, t_done = True, data.time

    if view:
        import time
        from mujoco import viewer
        with viewer.launch_passive(model, data) as v:
            v.cam.azimuth, v.cam.elevation, v.cam.distance = 90, -65, 9   # view from above
            v.cam.lookat[:] = [0, 0, 0]
            while v.is_running() and data.time < MAX_TIME and not reached:
                t0 = time.time()
                step_once()
                v.sync()
                time.sleep(max(0.0, model.opt.timestep - (time.time() - t0)))  # real-time speed
            print("Run finished (reached=%s). Close the window to exit." % reached)
            while v.is_running():       # keep the window open so you can look around
                time.sleep(0.1)
    else:
        while data.time < MAX_TIME and not reached:
            step_once()
    return boxes, np.array(path), reached, t_done, collisions


def save_plot(boxes, path, reached, name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, Circle
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_xlim(-ARENA, ARENA); ax.set_ylim(-ARENA, ARENA); ax.set_aspect("equal")
    for bx, by in boxes:
        ax.add_patch(Rectangle((bx - .25, by - .25), .5, .5, color="tab:red"))
    ax.add_patch(Circle(TARGET, TARGET_RADIUS, color="tab:green", alpha=.6))
    ax.plot(path[:, 0], path[:, 1], "b-", lw=1.5)
    ax.plot(*START, "ko")
    ax.set_title("Reached target" if reached else "Did NOT reach target")
    fig.savefig(name, dpi=120, bbox_inches="tight")


def save_gif(boxes, path, reached, name, fps=20, max_frames=150):
    """Animate the robot driving (top-down) and save as a GIF. Works with no graphics card."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.patches import Rectangle, Circle
    step = max(1, len(path) // max_frames)        # keep the GIF small
    pts = path[::step]
    fig, ax = plt.subplots(figsize=(4, 4), dpi=70)
    ax.set_xlim(-ARENA, ARENA); ax.set_ylim(-ARENA, ARENA); ax.set_aspect("equal")
    for bx, by in boxes:
        ax.add_patch(Rectangle((bx - .25, by - .25), .5, .5, color="tab:red"))
    ax.add_patch(Circle(TARGET, TARGET_RADIUS, color="tab:green", alpha=.6))
    trail, = ax.plot([], [], "b-", lw=1.2)
    robot, = ax.plot([], [], "ko", ms=8)

    def update(i):
        trail.set_data(pts[:i + 1, 0], pts[:i + 1, 1])
        robot.set_data([pts[i, 0]], [pts[i, 1]])
        ax.set_title(f"t = {i * step * 0.01:4.1f} s" + ("  (reached target)" if reached and i == len(pts) - 1 else ""))
        return trail, robot

    FuncAnimation(fig, update, frames=len(pts), blit=False).save(name, writer=PillowWriter(fps=fps))
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--view", action="store_true")
    ap.add_argument("--gif", action="store_true", help="also save run.gif (animation of the run)")
    ap.add_argument("--runs", type=int, default=1, help="run many random worlds and report the success rate")
    args = ap.parse_args()

    if args.runs > 1:
        ok = 0
        for s in range(args.runs):
            _, _, reached, t, col = run(s)
            ok += reached
            print(f"seed {s:3d}: {'OK  ' if reached else 'FAIL'}  time={t:5.1f}s  collisions={col}")
        print(f"\nSuccess rate: {ok}/{args.runs}")
    else:
        seed = args.seed if args.seed is not None else int(np.random.default_rng().integers(1000))
        boxes, path, reached, t, col = run(seed, view=args.view)
        print(f"seed={seed}  reached={reached}  time={t:.1f}s  collisions={col}")
        save_plot(boxes, path, reached, "run_result.png")
        print("Saved path plot to run_result.png")
        if args.gif:
            save_gif(boxes, path, reached, "run.gif")
            print("Saved animation to run.gif")
