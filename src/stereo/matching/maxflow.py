"""Integer push-relabel on the four-neighbour graph of one expansion move."""

import numpy as np
from numba import njit


@njit(cache=True)
def _sink_distances(neighbors, capacity, balance, queue, height):
    """Reverse BFS from unmet demand. Height N marks unreachable vertices."""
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
            if other < 0 or height[other] != count:
                continue
            # Traverse backwards only if other -> node has residual capacity.
            if capacity[other, edge ^ 1] > 0:
                height[other] = height[node] + 1
                queue[tail] = other
                tail += 1


@njit(cache=True)
def _discharge(neighbors, capacity, balance, queue, height, active):
    """Push excess downhill and relabel blocked vertices until the next BFS."""
    count = len(balance)
    head, tail = 0, active % count
    delivered = np.int64(0)
    work = 0
    # Refresh exact distances after four vertex scans per node on average.
    while active and work < 4 * count:
        node = queue[head]
        head = (head + 1) % count
        active -= 1
        while balance[node] > 0 and height[node] < count:
            lowest = count
            for edge in range(4):
                other = neighbors[node, edge]
                if other < 0 or capacity[node, edge] == 0:
                    continue
                if height[node] == height[other] + 1:
                    amount = min(balance[node], capacity[node, edge])
                    previous = balance[other]
                    reverse = edge ^ 1
                    if previous > np.iinfo(balance.dtype).max - amount:
                        raise OverflowError("Vertex excess exceeds the balance dtype.")
                    if capacity[other, reverse] > np.iinfo(capacity.dtype).max - amount:
                        raise OverflowError("Reverse arc exceeds the capacity dtype.")
                    balance[node] -= amount
                    balance[other] += amount
                    capacity[node, edge] -= amount
                    capacity[other, reverse] += amount

                    # Only the part covering unmet demand increases the flow.
                    if previous < 0:
                        delivered += min(balance[other], 0) - previous
                    # A vertex enters the FIFO only as it acquires excess.
                    if previous <= 0 < balance[other]:
                        queue[tail] = other
                        tail = (tail + 1) % count
                        active += 1
                    if balance[node] == 0:
                        break
                if capacity[node, edge] > 0:
                    lowest = min(lowest, height[other])
            if balance[node] > 0:
                height[node] = min(count, lowest + 1)
            work += 1
    return delivered


@njit(cache=True)
def minimum_cut(
    neighbors: np.ndarray, capacity: np.ndarray, balance: np.ndarray
) -> tuple[int, np.ndarray]:
    """Compute the maximum flow value and a minimum source partition.

    Parameters
    ----------
    neighbors : np.ndarray
        (N, 4) vertex indices, -1 for a missing neighbor. Slots (0, 1)
        and (2, 3) are reverse pairs, including for zero-capacity arcs.
    capacity : np.ndarray
        Nonnegative integer arc capacities (N, 4), updated in place.
    balance : np.ndarray
        Signed terminal capacities (N,), updated in place. Positive entries
        supply flow and negative entries demand it. Use int64 for large grids.

    Returns
    -------
    flow : int
        Total demand satisfied.
    source_side : np.ndarray
        Boolean mask (N,). Tied components belong to the source side.

    Raises
    ------
    OverflowError
        If a residual capacity or vertex excess would overflow its array.
    """
    count = len(balance)
    queue = np.empty(count, dtype=np.int32)
    height = np.empty(count, dtype=np.int32)
    flow = np.int64(0)
    while True:
        _sink_distances(neighbors, capacity, balance, queue, height)
        active = 0
        for node in range(count):
            if balance[node] > 0 and height[node] < count:
                queue[active] = node
                active += 1
        if active == 0:
            # No residual path connects supply to demand. Taking the
            # complement of sink reachability gives the maximal source set.
            return flow, height == count
        flow += _discharge(neighbors, capacity, balance, queue, height, active)
