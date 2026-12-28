"""Success rate measurements for the Tut09 notebook (MCTS for Robots)."""

import atexit
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from tqdm.auto import tqdm

from .scene import BOXES
from .search import SearchTree, run_mcts
from .simulator import BoardSimulator

CACHE_PATH = Path(__file__).parent.parent / "success_rates.json"


def load_boxes_once(seed: int, assumption: str, num_simulations: int, partial_credit: bool) -> bool:
    """
    Load all the boxes with MCTS, and check if it worked. One `BoardSimulator` is used for planning, and another one
    takes the place of the real robot. The empty box is chosen at random.

    Args:
        seed (int): The seed of this test.
        assumption (str): What the robot assumes about the empty box. "correct" is the box that is really empty,
            "wrong" is another box, and "unknown" is a belief with all the boxes.
        num_simulations (int): The number of simulations for each decision.
        partial_credit (bool): Whether the reward gives partial credit.

    Returns:
        bool: Whether all the boxes are on the board at the end.
    """
    rng = np.random.default_rng(seed)
    empty_box = str(rng.choice(BOXES))
    if assumption == "correct":
        belief = [empty_box]
    elif assumption == "wrong":
        belief = [str(rng.choice([box for box in BOXES if box != empty_box]))]
    else:
        belief = list(BOXES)

    simulator = BoardSimulator(seed=seed, partial_credit=partial_credit)
    reality = BoardSimulator(seed=seed + 1_000_000)
    reality.reset(empty_box)
    while not reality.is_done():
        tree = SearchTree(reality.loaded, belief)
        run_mcts(tree, simulator, num_simulations)
        action = tree.most_visited_action()
        tilt, stable = reality.step(action)

        # update the belief according to what the robot observes
        branch = tree.get_branch(action, tilt, stable)
        if assumption == "unknown" and branch is not None:
            belief = branch.belief
    return reality.is_stable()


def _skip_cleanup_at_exit():
    # OMPL crashes on Linux when Python cleans up before it exits, so the worker processes exit without cleaning up
    atexit.register(os._exit, 0)


def measure_success_rate(assumption: str, num_simulations: int, partial_credit: bool = True, num_tests: int = 200,
                         use_cache: bool = True) -> float:
    """
    Run `load_boxes_once` many times and return the fraction of successful tests. The tests take a few minutes, so
    their results are saved in `success_rates.json`. Use `use_cache=False` to run them again.
    """
    cache = json.loads(CACHE_PATH.read_text()) if CACHE_PATH.exists() else {}
    key = f"assumption={assumption}, num_simulations={num_simulations}, partial_credit={partial_credit}, num_tests={num_tests}"
    if not use_cache or key not in cache:
        arguments = [range(num_tests)] + [[value] * num_tests for value in (assumption, num_simulations, partial_credit)]
        with ProcessPoolExecutor(os.cpu_count(), mp_context=multiprocessing.get_context("spawn"),
                                 initializer=_skip_cleanup_at_exit) as executor:
            results = list(tqdm(executor.map(load_boxes_once, *arguments), total=num_tests, desc=key))
        cache[key] = sum(results)
        CACHE_PATH.write_text(json.dumps(cache, indent=4) + "\n")
    return cache[key] / num_tests
