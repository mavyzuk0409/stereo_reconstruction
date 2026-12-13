"""Integer maximum flow and minimum cut on a four-neighbour residual graph."""

import numpy as np
from numba import njit


@njit(cache=True)
def _sink_distances(neighbors, capacity, balance, queue, height):
    """Compute exact residual distances to unsatisfied sink terminals by reverse BFS."""
    count = len(balance)
    height[:] = count
    tail = 0
    for node in range(count):
        if balance[node] < 0:
            height[node] = 0
            queue[tail] = node
            tail += 1
    head = 0
    while head < tail:
        node = queue[head]
        head += 1
        for edge in range(4):
            other = neighbors[node, edge]
            if other >= 0 and height[other] == count and capacity[other, edge ^ 1] > 0:
                height[other] = height[node] + 1
                queue[tail] = other
                tail += 1


@njit(cache=True)
def minimum_cut(
    neighbors: np.ndarray, capacity: np.ndarray, balance: np.ndarray
) -> tuple:
    """Return the maximum transported supply and a minimum-cut source partition.

    Positive and negative balances are terminal supply and demand. Neighbour
    slots (0,1) and (2,3) are reverse pairs; -1 denotes a missing neighbour.
    Push-relabel updates both residual arc capacities and balances in place.
    """
    count = len(balance)
    initial_demand = -np.minimum(balance, 0).sum()
    queue = np.empty(count, np.int32)
    height = np.empty(count, np.int32)
    while True:
        _sink_distances(neighbors, capacity, balance, queue, height)
        # No supply can reach a sink. The sink-reachable complement is a
        # minimum source partition, including any free components on a tie.
        active = 0
        for node in range(count):
            if balance[node] > 0 and height[node] < count:
                queue[active] = node
                active += 1
        if active == 0:
            return initial_demand + np.minimum(balance, 0).sum(), height == count

        # A FIFO queue contains a node at most once: append it only when
        # its balance changes from nonpositive to positive.
        head, tail = 0, active % count
        work = 0
        while active and work < 4 * count:
            node = queue[head]
            head = (head + 1) % count
            active -= 1
            while balance[node] > 0 and height[node] < count and work < 4 * count:
                minimum_height = count
                for edge in range(4):
                    other = neighbors[node, edge]
                    if other < 0 or capacity[node, edge] == 0:
                        continue
                    if height[node] == height[other] + 1:
                        amount = min(balance[node], capacity[node, edge])
                        previous = balance[other]
                        # Internal excess can accumulate from many pixels.
                        balance[other] += amount
                        balance[node] -= amount
                        capacity[node, edge] -= amount
                        capacity[other, edge ^ 1] += amount
                        if previous <= 0 and balance[other] > 0:
                            queue[tail] = other
                            tail = (tail + 1) % count
                            active += 1
                        if balance[node] == 0:
                            break
                    if capacity[node, edge] > 0:
                        minimum_height = min(minimum_height, height[other])
                if balance[node] > 0:
                    height[node] = min(count, minimum_height + 1)
                work += 1
