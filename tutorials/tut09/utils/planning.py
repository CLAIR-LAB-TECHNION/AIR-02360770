"""Task planning for the Tut09 notebook (MCTS for Robots)."""

from unified_planning.engines.sequential_simulator import UPSequentialSimulator
from unified_planning.model import Problem


def bfs(problem: Problem) -> list:
    """The breadth-first search from the task planning tutorial. It also works for problems with numeric fluents."""
    sim = UPSequentialSimulator(problem)
    initial_state = sim.get_initial_state()
    visited = {initial_state}
    queue = [(initial_state, [])]  # (state, path)
    while queue:
        state, path = queue.pop(0)
        if sim.is_goal(state):
            return path
        for action, params in sim.get_applicable_actions(state):
            next_state = sim.apply(state, action, params)
            if next_state not in visited:
                visited.add(next_state)
                queue.append((next_state, path + [action(*params)]))

    raise Exception("No solution found")
