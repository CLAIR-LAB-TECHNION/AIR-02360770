"""The search for the Tut09 notebook (MCTS for Robots).

A small MCTS for a task with a handful of discrete actions and an unknown initial
state. It is a simplified version of POMCP (Silver and Veness, 2010). The notebook
explains how it works.
"""

import threading
from collections import Counter

import numpy as np

from .scene import BOXES, SLOTS
from .simulator import BoardSimulator

EXPLORATION = 0.5  # the constant c in the UCB formula

_tree_lock = threading.Lock()  # a thread must hold this lock whenever it reads or updates a search tree


class SearchTree:
    """The search tree of MCTS. Every branch of the tree is also a `SearchTree`.

    A tree does not know which box is really empty. It only knows what the robot knows, which is the slots of the loaded
    boxes, and the empty boxes that were sampled in the simulations that reached it.

    Args:
        loaded (dict[str, int]): The boxes that are already on the board, and the slot of each one.
        belief (list[str]): Samples of the empty box. For example, ["red", "blue"] means that the empty box is red or
            blue with equal probabilities.
        stable (bool): Whether all the loaded boxes are still on the board. If not, there are no more actions.

    Attributes:
        N (np.ndarray): State-action visits, with a row for each box and a column for each slot.
        Q (np.ndarray): The average reward of each action, in the same layout.
        branches (dict): The tree that follows each action and observation, as (action, (tilt, stable)) -> SearchTree.
    """

    def __init__(self, loaded: dict[str, int], belief: list[str], stable: bool = True):
        self.loaded = dict(loaded)
        self.belief = list(belief)
        self.branches = {}
        self.N = np.zeros((len(BOXES), len(SLOTS)), dtype=int)
        self.total_reward = np.zeros((len(BOXES), len(SLOTS)))

        # an action is applicable if its box is still on the table and its slot is free
        self.applicable = np.array([[stable and box not in loaded and slot not in loaded.values() for slot in SLOTS]
                                    for box in BOXES])

    @property
    def Q(self) -> np.ndarray:
        return self.total_reward / np.maximum(self.N, 1)

    def get_branch(self, action: tuple[str, int], tilt: int, stable: bool) -> "SearchTree | None":
        """Get the tree that follows an action and an observation, or None if no simulation has seen it."""
        return self.branches.get((action, (tilt, stable)))

    def most_visited_action(self) -> tuple[str, int]:
        return self._action(np.where(self.applicable, self.N, -1))

    def highest_value_action(self) -> tuple[str, int]:
        return self._action(np.where(self.applicable & (self.N > 0), self.Q, -1))

    def select_action(self) -> tuple[str, int]:
        """Choose the action with the highest UCB score. Actions without visits come first."""
        score = np.where(self.applicable, np.inf, -np.inf)
        visited = self.N > 0
        if visited.any():
            score[visited] = self.Q[visited] + EXPLORATION * np.sqrt(np.log(self.N.sum()) / self.N[visited])
        return self._action(score)

    def add_visit(self, action: tuple[str, int]):
        self.N[self._cell(action)] += 1

    def add_reward(self, action: tuple[str, int], reward: float):
        self.total_reward[self._cell(action)] += reward

    def empty_box_probabilities(self) -> dict[str, float]:
        counts = Counter(self.belief)
        return {box: counts[box] / max(len(self.belief), 1) for box in BOXES}

    def _cell(self, action: tuple[str, int]) -> tuple[int, int]:
        return BOXES.index(action[0]), SLOTS.index(action[1])

    def _action(self, table: np.ndarray) -> tuple[str, int]:
        row, column = np.unravel_index(table.argmax(), table.shape)
        return BOXES[row], SLOTS[column]


def run_mcts(tree: SearchTree, simulator: BoardSimulator, num_simulations: int):
    """
    Add simulations to a search tree.

    Args:
        tree (SearchTree): The search tree of the current state.
        simulator (BoardSimulator): The simulator that computes the outcomes of the actions.
        num_simulations (int): The number of simulations to add.
    """
    for _ in range(num_simulations):
        _simulate_once(tree, simulator)


class BackgroundSearch:
    """Grow the search tree in the background for as long as the `with` block runs.

    All the threads add their simulations to the same tree. When the block ends, every thread finishes its
    current simulation before it stops, so the tree never contains visits without a reward.

    Args:
        tree (SearchTree): The search tree of the current state.
        simulators (list[BoardSimulator]): One simulator for each thread.
        action (tuple[str, int]): An action that the robot has already chosen. If given, all simulations start with it.

    Attributes:
        simulation_counts (list[int]): The number of simulations that each thread ran.
    """

    def __init__(self, tree: SearchTree, simulators: list[BoardSimulator], action: tuple[str, int] = None):
        self.stop = threading.Event()
        if action is not None and len(tree.loaded) == len(BOXES) - 1:
            simulators = []  # the robot is loading the last box, so there is nothing left to plan
        self.simulation_counts = [0] * len(simulators)
        self.threads = [threading.Thread(target=self._run, args=(i, tree, simulator, action))
                        for i, simulator in enumerate(simulators)]

    def _run(self, i, tree, simulator, action):
        while not self.stop.is_set():
            _simulate_once(tree, simulator, action)
            self.simulation_counts[i] += 1

    def __enter__(self):
        for thread in self.threads:
            thread.start()
        return self

    def __exit__(self, *error):
        self.stop.set()
        for thread in self.threads:
            thread.join()


def _simulate_once(tree: SearchTree, simulator: BoardSimulator, action: tuple[str, int] = None):
    """Run one simulation and add it to the tree. If an action is given, the simulation starts with it."""
    # sample the empty box from the belief. the simulator treats it as the truth until the end of this simulation
    with _tree_lock:
        empty_box = tree.belief[simulator.rng.integers(len(tree.belief))]
    simulator.reset(empty_box, tree.loaded)

    # selection and expansion: go down the tree until we reach a branch that does not exist yet, and add it
    path = []
    while tree is not None and not simulator.is_done():
        with _tree_lock:
            if action is None:
                action = tree.select_action()  # uses only N and Q, which do not depend on the sampled box
            tree.add_visit(action)  # count the visit before we know the reward (virtual loss)
        path.append((tree, action))

        tilt, stable = simulator.step(action)  # the physics. other threads can use the tree in the meantime

        with _tree_lock:
            branch = tree.get_branch(action, tilt, stable)
            if branch is None:
                box, slot = action
                tree.branches[action, (tilt, stable)] = SearchTree({**tree.loaded, box: slot}, [empty_box], stable)
            else:
                branch.belief.append(empty_box)
        tree, action = branch, None

    # rollout: finish with random actions
    while not simulator.is_done():
        simulator.step(simulator.random_action())

    # backpropagation: add the reward to all the actions that we selected
    with _tree_lock:
        for visited, action in path:
            visited.add_reward(action, simulator.reward())
