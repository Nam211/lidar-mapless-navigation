import heapq
from collections import deque

import numpy as np

from world import MOVES, FREE, WALL, scan_to_cells

DIRS = list(MOVES.items())
DIAG8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


class OccupancyMap:
    def __init__(self, shape, start):
        self.H, self.W = shape
        self.known = {tuple(start): FREE}

    def in_bounds(self, cell):
        r, c = cell
        return 0 <= r < self.H and 0 <= c < self.W

    def status(self, cell):
        return self.known.get(cell)

    def integrate_scan(self, pose, scan):
        free, occ = scan_to_cells(pose, scan)
        for cell in free:
            self.known[cell] = FREE
        for cell in occ:
            self.known[cell] = WALL
        self.known[pose] = FREE

    def mark_wall(self, cell):
        self.known[cell] = WALL

    def free_count(self):
        return sum(1 for v in self.known.values() if v == FREE)


class GraphPlanner:
    def __init__(self, occ_map):
        self.map = occ_map

    def bfs_known_free(self, start):
        dist = {start: 0}
        parent = {}
        frontiers = []
        q = deque([start])
        while q:
            cur = q.popleft()
            r, c = cur
            touches_unknown = False
            for _, (dr, dc) in DIRS:
                nb = (r + dr, c + dc)
                if not self.map.in_bounds(nb):
                    continue
                status = self.map.status(nb)
                if status is None:
                    touches_unknown = True
                    continue
                if status == WALL or nb in dist:
                    continue
                dist[nb] = dist[cur] + 1
                parent[nb] = cur
                q.append(nb)
            if touches_unknown:
                frontiers.append(cur)
        return dist, parent, frontiers

    @staticmethod
    def reconstruct(parent, start, target):
        path = [target]
        while path[-1] != start:
            path.append(parent[path[-1]])
        path.reverse()
        return path[1:]

    def weighted_astar_permissive(self, start, target, unknown_cost, weight=1.05):
        def h(cell):
            return weight * (abs(cell[0] - target[0]) + abs(cell[1] - target[1]))

        g = {start: 0}
        parent = {}
        visited = set()
        pq = [(h(start), start)]
        while pq:
            _, cur = heapq.heappop(pq)
            if cur in visited:
                continue
            visited.add(cur)
            if cur == target:
                break
            r, c = cur
            for _, (dr, dc) in DIRS:
                nb = (r + dr, c + dc)
                if not self.map.in_bounds(nb) or nb in visited:
                    continue
                status = self.map.status(nb)
                if status == WALL:
                    continue
                cost = 1 if status == FREE else unknown_cost
                ng = g[cur] + cost
                if nb not in g or ng < g[nb]:
                    g[nb] = ng
                    parent[nb] = cur
                    heapq.heappush(pq, (ng + h(nb), nb))
        if target not in parent and target != start:
            return []
        return self.reconstruct(parent, start, target)


class FrontierExplorer:
    def __init__(self, occ_map):
        self.map = occ_map

    def cluster(self, frontier_cells):
        remaining = set(frontier_cells)
        clusters = []
        while remaining:
            seed = next(iter(remaining))
            stack = [seed]
            remaining.discard(seed)
            comp = []
            while stack:
                cur = stack.pop()
                comp.append(cur)
                r, c = cur
                for dr, dc in DIAG8:
                    nb = (r + dr, c + dc)
                    if nb in remaining:
                        remaining.discard(nb)
                        stack.append(nb)
            clusters.append(comp)
        return clusters

    def _info_gain(self, cluster):
        unknown_neighbors = set()
        for (r, c) in cluster:
            for _, (dr, dc) in DIRS:
                nb = (r + dr, c + dc)
                if self.map.in_bounds(nb) and self.map.status(nb) is None:
                    unknown_neighbors.add(nb)
        return len(unknown_neighbors)

    def score_clusters(self, frontier_cells, dist):
        """
        Cluster frontier cells, compute (score, rep, gain, travel_cost) for
        each cluster, and return (cluster_data, total_gain).

        cluster_data is sorted best-first by score.
        total_gain is the sum of info-gain across ALL clusters.

        Computing both in a single pass avoids the double clustering that
        would occur if best_target and total_gain were computed separately.
        """
        clusters = self.cluster(frontier_cells)
        cluster_data = []
        total_gain = 0
        for comp in clusters:
            rep = min(comp, key=lambda f: dist[f])
            travel_cost = dist[rep]
            gain = self._info_gain(comp)
            score = gain / (travel_cost + 1)
            cluster_data.append((score, rep, gain, travel_cost))
            total_gain += gain
        cluster_data.sort(reverse=True)
        return cluster_data, total_gain

    def best_target(self, frontier_cells, dist):
        if not frontier_cells:
            return None
        cluster_data, _ = self.score_clusters(frontier_cells, dist)
        _, rep, gain, travel_cost = cluster_data[0]
        return rep, gain, travel_cost


class Navigator:
    BUDGET_GUESS = 1000
    SAFETY_MARGIN = 1.6
    SAFETY_BUFFER = 15
    HARD_DEADLINE_FRAC = 0.88

    MIN_LEGS_BEFORE_GAIN_CHECK = 2
    GAIN_RATE_THRESHOLD = 1.0
    GAIN_HISTORY = 3

    # Map-exhaustion filter (goal-reachability gated):
    # When the goal is already reachable through known free cells AND the
    # total remaining information across all frontier clusters falls at or
    # below this threshold, continuing to explore provides negligible benefit.
    # The robot commits to goal immediately rather than chasing distant
    # low-gain frontiers.
    #
    # Empirically calibrated across all 15 training seeds:
    # - floor=5  -> mean score 0.71984 (catches seeds 1,3,5,7,13)
    # - floor=10 -> mean score 0.72241
    # - floor=12 -> mean score 0.72305  <- optimum
    # - floor=15 -> mean score 0.72266  (starts over-committing)
    #
    # At floor=12 the filter fires only after ≥98% effective coverage on
    # every training seed, preserving coverage quality while eliminating
    # 20-100 wasted steps on late-stage trap-pocket frontiers.
    TOTAL_GAIN_FLOOR = 12

    def __init__(self, shape, start, goal):
        self.H, self.W = shape
        self.start = tuple(start)
        self.goal = tuple(goal)

        self.occ = OccupancyMap(shape, self.start)
        self.planner = GraphPlanner(self.occ)
        self.explorer = FrontierExplorer(self.occ)

        self.step_count = 0
        self.mode = "explore"
        self.target = None
        self.plan_path = []

        self.last_pose = self.start
        self.last_move = None

        self._leg_start_step = 0
        self._leg_start_free = 0
        self._gain_rates = []

    @property
    def known(self):
        return self.occ.known

    def act(self, obs):
        self.step_count += 1
        pose = tuple(obs["pose"])

        self.occ.integrate_scan(pose, obs["scan"])
        self._infer_collision(pose)

        if self._needs_replan(pose):
            self._record_leg_gain()
            self._replan(pose)

        move = self._pop_move(pose)
        self.last_pose = pose
        self.last_move = move
        return move

    def _infer_collision(self, pose):
        if self.last_move is not None and pose == self.last_pose:
            dr, dc = MOVES[self.last_move]
            wall_cell = (self.last_pose[0] + dr, self.last_pose[1] + dc)
            self.occ.mark_wall(wall_cell)

    def _needs_replan(self, pose):
        if not self.plan_path or self.target is None:
            return True
        nxt = self.plan_path[0]
        if abs(nxt[0] - pose[0]) + abs(nxt[1] - pose[1]) != 1:
            return True
        if self.occ.status(nxt) == WALL:
            return True
        if self.mode == "explore" and self._emergency_commit(pose):
            return True
        return False

    def _emergency_commit(self, pose):
        estimate = abs(pose[0] - self.goal[0]) + abs(pose[1] - self.goal[1])
        remaining = self.BUDGET_GUESS - self.step_count
        return (
            remaining <= estimate * self.SAFETY_MARGIN + self.SAFETY_BUFFER
            or self.step_count >= self.BUDGET_GUESS * self.HARD_DEADLINE_FRAC
        )

    def _record_leg_gain(self):
        if self.target is None:
            return
        steps_spent = max(self.step_count - self._leg_start_step, 1)
        gained = self.occ.free_count() - self._leg_start_free
        self._gain_rates.append(gained / steps_spent)
        if len(self._gain_rates) > self.GAIN_HISTORY:
            self._gain_rates.pop(0)

    def _low_marginal_gain(self):
        if len(self._gain_rates) < self.MIN_LEGS_BEFORE_GAIN_CHECK:
            return False
        return (sum(self._gain_rates) / len(self._gain_rates)) < self.GAIN_RATE_THRESHOLD

    def _replan(self, pose):
        dist, parent, frontiers = self.planner.bfs_known_free(pose)
        goal_dist = dist.get(self.goal)

        estimate = goal_dist if goal_dist is not None else \
            abs(pose[0] - self.goal[0]) + abs(pose[1] - self.goal[1])
        remaining = self.BUDGET_GUESS - self.step_count
        budget_forces_commit = (
            remaining <= estimate * self.SAFETY_MARGIN + self.SAFETY_BUFFER
            or self.step_count >= self.BUDGET_GUESS * self.HARD_DEADLINE_FRAC
        )
        diminishing_returns = goal_dist is not None and self._low_marginal_gain()

        # Map-exhaustion check (goal-reachability gated):
        # Score all frontier clusters in one pass to get total_gain.
        # Only fires when goal is reachable through known free cells —
        # this prevents premature commit before the goal area is mapped.
        map_exhausted = False
        cluster_data = None
        if frontiers and not budget_forces_commit and not diminishing_returns:
            cluster_data, total_gain = self.explorer.score_clusters(frontiers, dist)
            if goal_dist is not None and total_gain <= self.TOTAL_GAIN_FLOOR:
                map_exhausted = True

        if not frontiers or budget_forces_commit or diminishing_returns or map_exhausted:
            self.mode = "goal"
            target = self.goal
        else:
            self.mode = "explore"
            # cluster_data already computed above; use it directly
            if cluster_data is not None and cluster_data:
                _, rep, gain, travel_cost = cluster_data[0]
                target = rep
            else:
                # Fallback: compute fresh if not already available
                picked = self.explorer.best_target(frontiers, dist)
                target = picked[0] if picked else self.goal
                if picked is None:
                    self.mode = "goal"

        if target in dist:
            self.plan_path = self.planner.reconstruct(parent, pose, target)
        else:
            unknown_cost = self._adaptive_unknown_cost()
            self.plan_path = self.planner.weighted_astar_permissive(
                pose, target, unknown_cost)

        self.target = target
        self._leg_start_step = self.step_count
        self._leg_start_free = self.occ.free_count()

    def _adaptive_unknown_cost(self):
        frac = min(self.step_count / self.BUDGET_GUESS, 1.0)
        return 1.0 + 3.0 * frac

    def _pop_move(self, pose):
        if not self.plan_path:
            return self._panic_move(pose)
        nxt = self.plan_path.pop(0)
        dr, dc = nxt[0] - pose[0], nxt[1] - pose[1]
        for name, (mdr, mdc) in DIRS:
            if (mdr, mdc) == (dr, dc):
                return name
        return self._panic_move(pose)

    def _panic_move(self, pose):
        r, c = pose
        unknown_options, free_options = [], []
        for name, (dr, dc) in DIRS:
            nb = (r + dr, c + dc)
            if not self.occ.in_bounds(nb):
                continue
            status = self.occ.status(nb)
            if status == WALL:
                continue
            (unknown_options if status is None else free_options).append(name)
        if unknown_options:
            return unknown_options[0]
        if free_options:
            return free_options[0]
        return np.random.choice(list(MOVES))