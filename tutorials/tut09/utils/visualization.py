"""Plots and videos for the Tut09 notebook (MCTS for Robots)."""

import matplotlib
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image, ImageDraw, ImageFont

from .scene import BOX_SIZE, BOXES, SLOTS, TILT_UNIT, get_tilt, slot_pose
from .search import SearchTree
from .simulator import BoardSimulator

BOX_COLORS = {"red": "#ec4647", "green": "#0aac23", "blue": "#257de0", "yellow": "#f2a600"}
VALUE_COLORS = LinearSegmentedColormap.from_list("value", ["#f3f8fe", "#84b9f3", "#1b64be"])
TEXT, MUTED = "#191919", "#666666"
FONT = matplotlib.get_data_path() + "/fonts/ttf/DejaVuSans.ttf"


#################### Plots ####################


def _clean(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=TEXT)
    ax.grid(False)


def plot_state_action_values(trees: dict[str, SearchTree]):
    """
    Show the statistics of the first action in one or more search trees. Each cell is an action. Its color and its
    large number are Q(s,a), and its small number is N(s,a).

    Args:
        trees (dict[str, SearchTree]): The search trees, with a title for each.
    """
    fig, axes = plt.subplots(1, len(trees), figsize=(5.4 * len(trees), 3.1), layout="constrained", squeeze=False)
    for ax, (title, tree) in zip(axes[0], trees.items()):
        for y, box in enumerate(BOXES):
            for x, slot in enumerate(SLOTS):
                value = tree.Q[y, x]
                ax.add_patch(plt.Rectangle((x - 0.48, y - 0.46), 0.96, 0.92, facecolor=VALUE_COLORS(value)))
                color = "white" if value > 0.7 else TEXT
                ax.text(x, y - 0.12, f"{value:.2f}", ha="center", va="center", color=color, fontsize=11)
                ax.text(x, y + 0.24, f"{tree.N[y, x]}", ha="center", va="center", color=color, fontsize=8)
        for (box, slot), style, label in [(tree.most_visited_action(), "-", "highest N(s,a)"),
                                          (tree.highest_value_action(), ":", "highest Q(s,a)")]:
            size = 0.92 if style == "-" else 0.80
            ax.add_patch(plt.Rectangle((SLOTS.index(slot) - size / 2, BOXES.index(box) - size / 2), size, size, fill=False,
                                       edgecolor=TEXT, linewidth=2, linestyle=style, label=label))
        ax.set(xlim=(-0.55, len(SLOTS) - 0.45), ylim=(len(BOXES) - 0.45, -0.55), xlabel="slot")
        ax.set_xticks(range(len(SLOTS)), [f"{slot:+d}" for slot in SLOTS])
        ax.set_yticks(range(len(BOXES)), BOXES)
        ax.set_title(title, fontsize=11, color=TEXT)
        _clean(ax)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False, labelcolor=TEXT, fontsize=9)
    plt.show()


def plot_success_rates(success_rates: dict[int, float], planning_times: dict[int, float]):
    """Show the success rate and the planning time for each number of simulations."""
    fig, ax = plt.subplots(figsize=(6, 3), layout="constrained")
    ax.plot(range(len(success_rates)), success_rates.values(), color="#257de0", linewidth=2, marker="o", markersize=8)
    for x, success_rate in enumerate(success_rates.values()):
        ax.annotate(f"{success_rate:.0%}", (x, success_rate), xytext=(0, 9), textcoords="offset points", ha="center", color=TEXT)
    ax.set_xticks(range(len(success_rates)), [f"{n}\n({planning_times[n]:.1f} s)" for n in success_rates])
    ax.set(ylim=(0, 1.12), yticks=[], xlabel="simulations for each decision (planning time)")
    ax.margins(x=0.08)
    ax.set_title("Success rate", fontsize=11, color=TEXT, loc="left")
    _clean(ax)
    ax.axhline(0, color=MUTED, linewidth=1)
    plt.show()


def plot_tilts(action: tuple[str, int], simulator: BoardSimulator, num_samples: int = 50):
    """
    Simulate the same action on an empty board many times, with a different box assumed to be empty each time, and show
    the tilt of the board in degrees next to the value that the robot observes.

    Args:
        action (tuple[str, int]): The box to load, and the slot to place it on.
        simulator (BoardSimulator): The simulator.
        num_samples (int): The number of simulations for each box.
    """
    fig, ax = plt.subplots(figsize=(8, 2.6), layout="constrained")
    observed = set()
    for y, empty_box in enumerate(BOXES):
        tilts = []
        for _ in range(num_samples):
            simulator.reset(empty_box)
            tilt, _ = simulator.step(action)
            observed.add(tilt)
            tilts.append(get_tilt(simulator.data))
        ax.scatter(tilts, np.full(num_samples, y), s=40, color=BOX_COLORS[empty_box], alpha=0.5, linewidth=0)

    # the tilts that are rounded to the same value
    for tilt in range(min(observed | {0}) - 1, max(observed | {0}) + 2):
        ax.axvline((tilt - 0.5) * TILT_UNIT, color="#d0d0d0", linewidth=1, zorder=0)
        ax.text(tilt * TILT_UNIT, -0.75, f"{tilt}", ha="center", fontsize=11,
                color=TEXT if tilt in observed else "#b0b0b0", weight="bold" if tilt in observed else "normal")
    ax.set(xlim=((min(observed | {0}) - 1.5) * TILT_UNIT, (max(observed | {0}) + 1.5) * TILT_UNIT),
           ylim=(len(BOXES) - 0.5, -1.1), xlabel="tilt of the board in degrees")
    ax.set_yticks([-0.75, *range(len(BOXES))], ["observed tilt", *[f"{box} is empty" for box in BOXES]])
    ax.set_title(f"Tilt after load({action[0]}, {action[1]:+d})", fontsize=11, color=TEXT)
    _clean(ax)
    plt.show()


def plot_belief_update(tree: SearchTree, action: tuple[str, int]):
    """Show the samples of the empty box in the root of a tree, and in every branch that follows an action."""
    trees = [("root of the tree", tree)]
    total = sum(len(branch.belief) for (a, _), branch in tree.branches.items() if a == action)
    for (a, (tilt, stable)), branch in sorted(tree.branches.items(), key=lambda item: -len(item[1].belief)):
        if a == action and stable:
            trees.append((f"branch of tilt {tilt}\n({len(branch.belief)} of {total} simulations)", branch))

    fig, axes = plt.subplots(1, len(trees), figsize=(2.7 * len(trees), 2.4), layout="constrained", squeeze=False)
    for ax, (title, node) in zip(axes[0], trees):
        probabilities = node.empty_box_probabilities()
        bars = ax.bar(BOXES, probabilities.values(), width=0.6, color=[BOX_COLORS[box] for box in BOXES])
        ax.bar_label(bars, fmt=lambda p: f"{p:.0%}", fontsize=9, color=TEXT, padding=2)
        ax.set_title(title, fontsize=10, color=TEXT)
        ax.set(ylim=(0, 1.15), yticks=[])
        _clean(ax)
        ax.axhline(0, color=MUTED, linewidth=1)
    fig.suptitle(f"Probability that each box is empty, for load({action[0]}, {action[1]:+d})", fontsize=11, color=TEXT)
    plt.show()


def plot_timelines(recordings: dict[str, list[dict]]):
    """
    Show when the robot was planning and when it was moving.

    Args:
        recordings (dict[str, list[dict]]): The snapshots of each run, with a title for each.
    """
    colors = {"planning": "#257de0", "moving": "#f47230"}
    fig, ax = plt.subplots(figsize=(9, 2.6), layout="constrained")
    for i, snapshots in enumerate(recordings.values()):
        start = 0
        for snapshot, following in zip(snapshots, snapshots[1:] + [None]):
            if following is not None and following["title"] == snapshot["title"]:
                continue  # the robot is still doing the same thing
            for activity in snapshot["activities"]:
                ax.barh(i + (-0.17 if activity == "planning" else 0.17), snapshot["time"] - start, left=start, height=0.32,
                        color=colors[activity], edgecolor="white", linewidth=1.5)
            start = snapshot["time"]
            if following is None or not following["activities"]:
                break  # the robot is done
        ax.text(start + 0.4, i, f"{start:.0f} s", va="center", color=TEXT, fontsize=11)
    ax.set_yticks(range(len(recordings)), recordings.keys())
    ax.set(xlabel="time (seconds)", ylim=(len(recordings) - 0.5, -0.5))
    ax.margins(x=0.08)
    ax.set_xlim(left=0)
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()], colors, frameon=False, ncols=2,
               loc="outside upper right", labelcolor=TEXT, fontsize=9)
    _clean(ax)
    plt.show()


#################### Videos ####################


def take_snapshot(data: mujoco.MjData, tree: SearchTree, action: tuple[str, int] = None, planning: bool = True) -> dict:
    """
    Record where the robot is and what it is planning right now, so that `render_snapshots` can draw it later. We don't
    draw it immediately, because this would take time from the search.

    Args:
        data (mujoco.MjData): The MuJoCo data object.
        tree (SearchTree): The search tree of the current state.
        action (tuple[str, int]): The action that the robot is executing, if any.
        planning (bool): Whether the search is running at the moment.

    Returns:
        dict: The positions of all the joints, and everything that `render_snapshots` shows about the search.
    """
    is_last_box = action is not None and tree.applicable.any(axis=1).sum() == 1
    activities = ["moving"] * (action is not None) + ["planning"] * (planning and not is_last_box)

    # the title of the panel, and the trees that we show in it, with a label for each
    if not tree.applicable.any():
        title, trees = "There is nothing left to load", []
    elif action is None:
        title, trees = "What should I load now?", [("now", tree)]
    elif is_last_box:
        title, trees = f"load({action[0]}, {action[1]:+d}) is the last box", []
    else:
        title = f"What comes after load({action[0]}, {action[1]:+d})?"
        branches = [(tilt, branch) for (a, (tilt, stable)), branch in list(tree.branches.items()) if a == action and stable]
        branches = sorted(branches, key=lambda item: -len(item[1].belief))[:3]  # the most likely tilts
        trees = [(f"if I see tilt {tilt:+d}", branch) for tilt, branch in branches]
    return dict(
        time=data.time,
        qpos=data.qpos.copy(),
        activities=activities,
        title=title,
        # the next action in every branch, and the number of simulations that it is based on
        next_actions=[(label, branch.most_visited_action() if branch.N.any() else None, int(branch.N.sum()))
                      for label, branch in trees],
        expected_plan=_get_expected_plan(tree, action),
        belief=tree.empty_box_probabilities(),
    )


def _get_expected_plan(tree: SearchTree, action: tuple[str, int] = None) -> list[tuple[str, int]]:
    """Follow the most visited actions and their most common outcomes. Skip the action that is already being executed."""
    plan = []
    while tree is not None and tree.N.any():
        chosen = action or tree.most_visited_action()
        if action is None:
            plan.append(chosen)
        branches = [branch for (a, _), branch in list(tree.branches.items()) if a == chosen]
        tree = max(branches, key=lambda branch: len(branch.belief), default=None)
        action = None
    return plan


def render_snapshots(model: mujoco.MjModel, snapshots: list[dict]) -> list[np.ndarray]:
    """
    Render the robot next to what it was planning at the time.

    The left side shows the robot. Transparent boxes show where it plans to put the next boxes if it sees what it
    expects the most. The right side shows the next action for every observation, and the belief about the empty box.
    """
    data = mujoco.MjData(model)
    font = ImageFont.truetype(FONT, 13)
    frames, panel = [], None
    with mujoco.Renderer(model) as renderer:
        for i, snapshot in enumerate(snapshots):
            data.qpos[:] = snapshot["qpos"]
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera="frontview")
            for (box, slot), alpha in zip(snapshot["expected_plan"], [0.6, 0.4, 0.3, 0.2]):
                _add_transparent_box(renderer.scene, data, box, slot, alpha)
            image = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(image)
            draw.text((8, 6), " + ".join(snapshot["activities"]) or "done", font=font, fill="white")
            draw.text((312, 6), f"{snapshot['time']:.1f} s", font=font, fill="white", anchor="ra")

            if i % 5 == 0 or snapshot["title"] != snapshots[i - 1]["title"]:  # the plan changes slower than the robot
                panel = _draw_plan(snapshot, image.height)
            frames.append(np.hstack([np.array(image), panel]))
    return frames


def _add_transparent_box(scene: mujoco.MjvScene, data: mujoco.MjData, box: str, slot: int, alpha: float):
    position, rotation = slot_pose(data, slot)
    rgba = np.array([*matplotlib.colors.to_rgb(BOX_COLORS[box]), alpha], dtype=np.float32)
    mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_BOX, np.full(3, BOX_SIZE / 2), position,
                        rotation.flatten(), rgba)
    scene.ngeom += 1


def _draw_plan(snapshot: dict, height: int, width: int = 320) -> np.ndarray:
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    small, normal = ImageFont.truetype(FONT, 11), ImageFont.truetype(FONT, 13)

    draw.text((12, 6), snapshot["title"], font=normal, fill=TEXT)
    total = max(sum(n for _, _, n in snapshot["next_actions"]), 1)
    for i, (label, action, n) in enumerate(snapshot["next_actions"]):
        y = 32 + 44 * i
        draw.text((12, y), label, font=small, fill=MUTED)
        if action is None:
            draw.text((30, y + 15), "no plan yet", font=normal, fill=TEXT)
            continue
        box, slot = action
        draw.rectangle((12, y + 17, 24, y + 29), fill=BOX_COLORS[box])
        draw.text((30, y + 15), f"load({box}, {slot:+d})", font=normal, fill=TEXT)
        draw.rectangle((160, y + 17, 160 + 80 * n / total, y + 29), fill="#84b9f3")
        draw.text((246, y + 16), f"N(s)={n}", font=small, fill=TEXT)

    draw.text((12, 172), "Which box is empty?", font=normal, fill=TEXT)
    for i, (box, probability) in enumerate(snapshot["belief"].items()):
        x = 12 + 76 * i
        draw.rectangle((x, 194, x + 66, 206), outline=BOX_COLORS[box])
        if probability > 0:
            draw.rectangle((x, 194, x + 66 * probability, 206), fill=BOX_COLORS[box])
        draw.text((x, 209), f"{box} {probability:.0%}", font=small, fill=TEXT)
    return np.array(image)
