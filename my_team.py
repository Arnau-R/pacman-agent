# my_team.py
# ---------------
# Licensing Information: Please do not distribute or publish solutions to this
# project. You are free to use and extend these projects for educational
# purposes. The Pacman AI projects were developed at UC Berkeley, primarily by
# John DeNero (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# For more info, see http://inst.eecs.berkeley.edu/~cs188/sp09/pacman.html

"""Adaptive capture-the-flag team: graph search, belief tracking and local minimax.
Python 3.8; no external dependencies or access to hidden configurations.
"""
from collections import deque, Counter
from heapq import heappush, heappop, heapify
from math import floor, ceil
from time import perf_counter

from contest.capture_agents import CaptureAgent
from contest.game import Directions

INF = 100000
MOVES = ((Directions.NORTH, 0, 1), (Directions.SOUTH, 0, -1),
         (Directions.EAST, 1, 0), (Directions.WEST, -1, 0))


def create_team(first_index, second_index, is_red,
                first='OffensiveReflexAgent', second='DefensiveReflexAgent',
                num_training=0):
    classes = {'OffensiveReflexAgent': OffensiveReflexAgent,
               'DefensiveReflexAgent': DefensiveReflexAgent,
               'StrategicAgent': StrategicAgent}
    shared = {'graph': None, 'intentions': {}}
    a, b = classes[first](first_index), classes[second](second_index)
    for agent in (a, b):
        agent.shared = shared
    return [a, b]


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


class Maze:
    """Static graph; BFS distance tables are generated lazily and reused."""
    def __init__(self, walls, red):
        self.mid = walls.width // 2
        self.red = red
        self.cells = [(x, y) for x in range(walls.width)
                      for y in range(walls.height) if not walls[x][y]]
        self.adj = {}
        cells = set(self.cells)
        for x, y in self.cells:
            self.adj[x, y] = [(a, (x + dx, y + dy)) for a, dx, dy in MOVES
                              if (x + dx, y + dy) in cells]
        self.home = {p for p in cells if (p[0] < self.mid) == red}
        self.away = cells - self.home
        self.gates = sorted(p for p in self.home
                            if any(q in self.away for _, q in self.adj[p]))
        self.entries = sorted(q for p in self.gates for _, q in self.adj[p]
                              if q in self.away)
        self.cache = {}
        self.home_dist = self.multi_source(self.gates)
        self.traps = self.find_traps()

    def snap(self, p):
        if p is None:
            return None
        q = (int(p[0] + .5), int(p[1] + .5))
        if q in self.adj:
            return q
        options = [(x, y) for x in (floor(p[0]), ceil(p[0]))
                   for y in (floor(p[1]), ceil(p[1])) if (x, y) in self.adj]
        return min(options, key=lambda q: manhattan(p, q)) if options else None

    def multi_source(self, sources):
        d = {p: 0 for p in sources}
        queue = deque(d)
        while queue:
            p = queue.popleft()
            for _, q in self.adj[p]:
                if q not in d:
                    d[q] = d[p] + 1
                    queue.append(q)
        return d

    def distances(self, p):
        if p not in self.cache:
            self.cache[p] = self.multi_source([p]) if p in self.adj else {}
        return self.cache[p]

    def d(self, p, q):
        return self.distances(p).get(q, INF)

    def hd(self, p):
        return self.home_dist.get(p, INF) if p in self.away else 0

    def find_traps(self):
        # Peel leaves on the enemy side. Each removed cell has one exit into
        # the surviving graph: a mandatory landmark for escape.
        degree = {p: len(self.adj[p]) for p in self.away}
        queue = deque(p for p, n in degree.items() if n <= 1)
        parent = {}
        while queue:
            p = queue.popleft()
            if p in parent:
                continue
            live = [q for _, q in self.adj[p] if q not in parent]
            if len(live) > 1:
                continue
            parent[p] = live[0] if live else None
            for q in live:
                if q in degree:
                    degree[q] -= 1
                    if degree[q] <= 1:
                        queue.append(q)
        result = {}
        for p in parent:
            q, depth = p, 0
            while q in parent and parent[q] is not None:
                q = parent[q]
                depth += 1
            if q not in parent:
                result[p] = (q, depth)
        return result


class StrategicAgent(CaptureAgent):
    preferred_defender = False
    TURN_BUDGET = .68

    def register_initial_state(self, game_state):
        super().register_initial_state(game_state)
        self.start = game_state.get_agent_position(self.index)
        self.shared = getattr(self, 'shared', {'graph': None, 'intentions': {}})
        if self.shared['graph'] is None:
            self.shared['graph'] = Maze(game_state.get_walls(), self.red)
        self.maze = self.shared['graph']
        self.team = tuple(self.get_team(game_state))
        self.opponents = tuple(self.get_opponents(game_state))
        self.partner = next(i for i in self.team if i != self.index)
        self.beliefs = {}
        self.last_time = None
        self.last_food = set(self.get_food_you_are_defending(game_state).as_list())
        self.last_caps = set(self.get_capsules_you_are_defending(game_state))
        self.history = deque(maxlen=12)
        self.goal = None
        self.mode = None
        self.retreat = False
        self.deadline = 0

    def pos(self, s, i):
        return self.maze.snap(s.get_agent_state(i).get_position())

    def score(self, s):
        # CaptureAgent.get_score is already relative to the team's colour.
        if hasattr(self, 'get_score'):
            return self.get_score(s)
        v = s.get_score()
        return v if self.red else -v

    def observe(self, s):
        """Predict a distribution, then condition on sight and noisy ranges.
        Missing food gives additional soft evidence, not an exact location.
        """
        m = self.maze
        own = self.pos(s, self.index)
        mate = self.pos(s, self.partner)
        food = set(self.get_food_you_are_defending(s).as_list())
        caps = set(self.get_capsules_you_are_defending(s))
        lost = (self.last_food - food) | (self.last_caps - caps)
        self.last_food, self.last_caps = food, caps
        now = s.data.timeleft
        steps = 1 if self.last_time is None else max(1, min(3, (self.last_time-now+3)//4))
        self.last_time = now
        noisy = s.get_agent_distances() if hasattr(s, 'get_agent_distances') else None
        if noisy is None and hasattr(s, 'get_agent_distances_noisy'):
            noisy = s.get_agent_distances_noisy()
        for i in self.opponents:
            enemy = s.get_agent_state(i)
            visible = self.pos(s, i)
            if visible is not None:
                self.beliefs[i] = {visible: 1.0}
                continue
            side = m.home if enemy.is_pacman else m.away
            allowed = [p for p in side if manhattan(p, own) > 5 and
                       (mate is None or manhattan(p, mate) > 5)]
            if not allowed:
                allowed = list(side)
            old = self.beliefs.get(i, {})
            pred = dict(old)
            for _ in range(steps):
                new = Counter()
                for p, w in pred.items():
                    nxt = [p] + [q for _, q in m.adj[p]]
                    for q in nxt:
                        new[q] += w / len(nxt)
                pred = new
            weights = {}
            # Small prior mass handles captures, unseen border crossings,
            # and imperfect motion assumptions without collapsing the filter.
            background = .035 / max(1, len(allowed))
            reading = noisy[i] if noisy is not None and i < len(noisy) else None
            for p in allowed:
                weight = pred.get(p, 0.0) + background
                if reading is not None:
                    true_d = manhattan(own, p)
                    if hasattr(s, 'get_distance_prob'):
                        weight *= s.get_distance_prob(true_d, reading)
                    else:
                        weight *= 1.0 if abs(true_d-reading) <= 6 else .001
                if lost and enemy.is_pacman:
                    dd = min(m.d(p, q) for q in lost)
                    weight *= 1.0 + 8.0 / (1.0 + dd * dd)
                if weight > 0:
                    weights[p] = weight
            z = sum(weights.values())
            self.beliefs[i] = ({p: w/z for p, w in weights.items()} if z else
                               {p: 1.0/max(1, len(allowed)) for p in allowed})

    def threat_maps(self, s):
        """Visible enemy arrival bounds plus a softer hidden-enemy risk field."""
        m = self.maze
        ghosts = []
        hidden = Counter()
        for i in self.opponents:
            e = s.get_agent_state(i)
            p = self.pos(s, i)
            if e.is_pacman:
                continue
            timer = e.scared_timer
            if p is not None:
                ghosts.append((p, timer, m.distances(p)))
            elif timer <= 5:
                for q, w in self.beliefs.get(i, {}).items():
                    if w < .005:
                        continue
                    # Only a radius-four neighborhood is needed here.
                    visited = {q}
                    frontier = [q]
                    for d in range(5):
                        nxt = []
                        for r in frontier:
                            if r in m.away:
                                hidden[r] += w * (5-d)/5
                            for _, rr in m.adj[r]:
                                if rr not in visited:
                                    visited.add(rr)
                                    nxt.append(rr)
                        frontier = nxt
        self.ghosts = ghosts
        self.hidden_risk = hidden
        self.arrival = {p: min((max(timer, ds.get(p, INF)) for _, timer, ds in ghosts),
                               default=INF) for p in m.away}

    def danger(self, p):
        return self.arrival.get(p, INF)

    def step_risk(self, p, step=1):
        if p in self.maze.home:
            return 0.0
        # A defender can travel at most one tile per move. Penalize near-term
        # interceptions, not all future cells it could theoretically reach.
        d = self.danger(p)
        risk = 0.0
        if d <= 1:
            risk += 35.0
        elif d <= 2:
            risk += 10.0
        elif d <= 4:
            risk += (5-d)*1.5
        risk += 1.8 * self.hidden_risk[p]
        trap = self.maze.traps.get(p)
        if trap:
            exit_p, depth = trap
            arrival = self.danger(exit_p)
            if arrival <= depth + min(step, 4) + 1:
                risk += min(18.0, 3.0 + 2.0*depth)
        return risk

    def route_field(self, targets, defensive=False, scared=False):
        """Reverse UCS: minimum risk-adjusted cost from every tile to goals.
        Edges cost >= 1. Allows fast evaluation of all legal first actions.
        """
        m = self.maze
        dist = {p: 0.0 for p in targets if p in m.adj}
        heap = [(0.0, p) for p in dist]
        heapify(heap)
        while heap and perf_counter() < self.deadline:
            g, p = heappop(heap)
            if g != dist[p]:
                continue
            risk = 0.0 if defensive else self.step_risk(p)
            if not defensive and p in targets and p in self.capsules:
                risk *= .08
            if defensive and scared:
                risk = 4.0 * max(0, 3-self.invader_distance.get(p, INF))
            for _, q in m.adj[p]:
                if defensive and q in m.away:
                    continue
                cost = g + 1.0 + risk
                if cost < dist.get(q, INF):
                    dist[q] = cost
                    heappush(heap, (cost, q))
        return dist

    def astar(self, start, goal, field=None):
        """A* with exact static maze distance as admissible lower bound.
        Risk is nonnegative; the map and risk are frozen during this search.
        """
        m = self.maze
        h = m.distances(goal)
        heap = [(h.get(start, INF), 0.0, 0, start, None)]
        best = {start: 0.0}
        expanded = 0
        while heap and expanded < 1400 and perf_counter() < self.deadline:
            _, g, n, p, first = heappop(heap)
            if g != best[p]:
                continue
            if p == goal:
                return g, first
            expanded += 1
            for a, q in m.adj[p]:
                # Constant cost for a particular cell keeps A* state Markov.
                risk = self.step_risk(q)
                if q == goal and q in getattr(self, 'capsules', ()):
                    risk *= .08  # capsule is consumed before collision
                ng = g + 1 + risk
                if ng < best.get(q, INF):
                    best[q] = ng
                    heappush(heap, (ng+h.get(q, INF), ng, n+1, q, first or a))
        return INF, None

    def role(self, s, p, remaining, score):
        m = self.maze
        own = s.get_agent_state(self.index)
        invaders = [i for i in self.opponents if s.get_agent_state(i).is_pacman]
        # Always protect food if one defender can do it cheaply, but exploit
        # an unguarded enemy half and double-attack when no one is invading.
        if own.num_carrying and own.is_pacman:
            if self.retreat or remaining <= m.hd(p)+5:
                return 'attack'
        if invaders:
            candidates = []
            for i in self.team:
                e = s.get_agent_state(i)
                q = self.pos(s, i)
                if q is None:
                    continue
                expected = []
                for j in invaders:
                    target = self.pos(s, j)
                    if target is not None:
                        expected.append(m.d(q, target))
                    else:
                        probs = self.beliefs.get(j, {})
                        expected.append(sum(w*m.d(q, r) for r, w in probs.items()) if probs else 20)
                cost = min(expected, default=20) + 2.0*e.num_carrying
                cost += (3.0 + .3*m.hd(q)) if e.is_pacman else 0.0
                cost += min(12, e.scared_timer)*.7
                cost += 0.0 if i == self.team[-1] else 1.0
                candidates.append((cost, i))
            if candidates and self.index == min(candidates)[1] and not (own.is_pacman and own.num_carrying >= 3):
                return 'defend'
            if score > 0 and remaining < 35 and own.num_carrying == 0:
                return 'defend'
        # Endgame: protect a banked advantage rather than a speculative raid.
        if score > 0 and own.num_carrying == 0:
            if remaining <= 22 or (self.preferred_defender and remaining <= 65):
                return 'defend'
        return 'attack'

    def defensive_goal(self, s, p):
        m = self.maze
        own = s.get_agent_state(self.index)
        invaders = [i for i in self.opponents if s.get_agent_state(i).is_pacman]
        estimates = []
        self.invader_distance = {}
        for i in invaders:
            e = s.get_agent_state(i)
            q = self.pos(s, i)
            if q is not None:
                estimates.append((i, q, 1.0, e.num_carrying))
                for r, d in m.distances(q).items():
                    self.invader_distance[r] = min(d, self.invader_distance.get(r, INF))
            else:
                for q, w in sorted(self.beliefs.get(i, {}).items(), key=lambda v: -v[1])[:6]:
                    estimates.append((i, q, w, e.num_carrying))
        if p in m.away:
            return min(m.gates, key=lambda g: m.d(p, g) + self.step_risk(g), default=self.start)
        if estimates:
            if own.scared_timer > 0:
                # Stay close enough to resume pursuit but avoid contact.
                if self.invader_distance:
                    return min(m.home, key=lambda q: abs(self.invader_distance.get(q, INF)-4)*2
                               + .45*m.d(p, q) + (12 if self.invader_distance.get(q, INF) < 3 else 0))
            # Intercept a likely exit if we can arrive before the invader.
            # Give extra weight to carriers and nearby exit routes.
            def priority(item):
                i, q, w, carry = item
                return w*(2+min(carry, 8))/(2+m.d(p, q))
            i, target, _, carry = max(estimates, key=priority)
            gates = sorted(m.gates, key=lambda g: m.d(target, g))
            viable = [g for g in gates[:3] if m.d(p, g) <= m.d(target, g)
                      and m.d(target, g) <= (m.d(target, gates[0])+3)] if gates else []
            if viable and (carry >= 2 or m.d(target, gates[0]) <= 5):
                return min(viable, key=lambda g: m.d(target, g)+.6*m.d(p, g))
            # Hidden intruders: choose a reachable high posterior-density tile.
            return target
        defended = self.last_food | self.last_caps
        if not m.gates:
            return self.start
        mate = self.pos(s, self.partner)
        # Patrol a high-coverage gate. If both defend, split the frontier.
        def coverage(g):
            v = sum(1.0/(2+m.d(g, q)) for q in defended)
            if mate in m.home and self.shared['intentions'].get(self.partner, (None,))[0] == 'defend':
                v += .12*min(10, m.d(g, mate))
            return v - .025*m.d(p, g)
        return max(m.gates, key=coverage)

    def offensive_goal(self, s, p, remaining, score):
        m = self.maze
        own = s.get_agent_state(self.index)
        carry = own.num_carrying
        food = set(self.get_food(s).as_list())
        self.capsules = set(self.get_capsules(s))
        partner = self.pos(s, self.partner)
        if not own.is_pacman or not carry:
            self.retreat = False
        closest = self.danger(p)
        home_d = m.hd(p)
        # Deposit at a dynamic threshold; exploit frightened opponents for
        # larger raids and retreat sooner when a banked lead is enough.
        frightened = min((s.get_agent_state(i).scared_timer for i in self.opponents), default=0)
        threshold = 7 if frightened > home_d+9 else 4
        if home_d <= 3:
            threshold = min(threshold, 3)
        if score < -3 and remaining < 85:
            threshold = max(threshold, min(9, -score+1))
        if score > 0 and remaining < 85:
            threshold = 2
        if carry and (carry >= threshold or closest <= 4 or remaining <= home_d+5
                      or len(food) <= 2 or (score <= 0 < score+carry and remaining < 45)):
            self.retreat = True
        if self.retreat or (own.is_pacman and not food):
            gates = m.gates or [self.start]
            # Try every crossing using UCS, rather than heading for the
            # geometrically closest exit even if it is guarded.
            field = self.route_field(gates)
            return gates, field, True
        if not food and not self.capsules:
            return m.gates or [self.start], self.route_field(m.gates), True
        # Candidate generation: nearest, dense clusters, and each teammate's
        # natural region. Exact BFS distance is a relaxed lower bound.
        near = sorted(food, key=lambda q: m.d(p, q))[:12]
        alternatives = sorted(food, key=lambda q: m.d(p, q)+.35*m.hd(q)
                              - .30*min(15, m.d(partner, q)))[:6] if partner else []
        candidates = list(dict.fromkeys(near+alternatives+sorted(self.capsules)))
        best, best_goal, best_action = -INF, None, None
        intent = self.shared['intentions'].get(self.partner)
        other_goal = intent[1] if intent and intent[0] == 'attack' else None
        for q in candidates:
            if perf_counter() >= self.deadline-.07:
                break
            d = m.d(p, q)
            if d >= INF:
                continue
            is_capsule = q in self.capsules
            cost, first = self.astar(p, q)
            if cost >= INF:
                continue
            # Reward food clusters reachable immediately after this target.
            density = sum(1.0/(1+m.d(q, r)) for r in food if r != q and m.d(q, r) <= 5)
            value = 7.0 + min(4.0, density*1.4) - .15*m.hd(q)
            if is_capsule:
                # Capsules are valuable when a defender threatens the raid;
                # save them when the opposing team is already scared.
                value = 9 + (8 if closest <= 7 or self.danger(q) <= 5 else 0)
                if frightened > 10:
                    value -= 8
            if q in m.traps and not is_capsule:
                exit_p, depth = m.traps[q]
                value -= .6*depth
                if self.danger(exit_p) <= d+depth+1:
                    value -= 8
            if other_goal is not None:
                value -= 3.5 if q == other_goal else 1.6/(1+m.d(q, other_goal))
            if partner is not None and not is_capsule:
                if m.d(partner, q)+2 < d and partner in m.away:
                    value -= 2.2
            value -= .12*max(0, d+m.hd(q)-remaining+3)
            utility = value/(3.0+cost) - .10*self.step_risk(q)
            stalled = len(self.history) >= 8 and len(set(self.history)) <= 4
            if stalled:
                utility -= .16*self.history.count(q)
                if q == self.goal and p in m.home:
                    utility -= .35
            elif self.goal == q and self.mode == 'attack':
                utility += .10
            if utility > best:
                best, best_goal, best_action = utility, q, first
        if best_goal is None:
            best_goal = min(food or self.capsules, key=lambda q: m.d(p, q))
        field = self.route_field([best_goal])
        # The capsule exception is represented in A*; preserve its first move
        # as a modest preference, not a command that bypasses safety checks.
        self.planned_first = best_action
        return [best_goal], field, False

    def local_minimax(self, p, enemy, goal_field, attack, carry, depth, enemy_turn=True):
        """Depth-limited adversarial search with alpha-beta pruning.

        This is a local two-agent abstraction of the four-player game. Neither
        player can pass through walls. A collision captures the invading agent.
        The full game engine is used separately for each real root successor.
        """
        m = self.maze
        deadline = self.deadline-.012
        start_dist = goal_field.get(p, 30.0)
        nodes = 0

        def search(a, b, left, minimizing, alpha, beta):
            nonlocal nodes
            nodes += 1
            if a == b:
                return (-95-left*2-carry*4) if a in m.away else (75+left*2)
            if left == 0 or nodes >= 1700 or perf_counter() >= deadline:
                dd = m.d(a, b)
                progress = max(-6, min(6, start_dist-goal_field.get(a, start_dist+6)))
                if attack:
                    if a in m.away and b in m.away:
                        return 1.2*min(6, dd) + .6*progress - 3.0
                    return 2.0 + .8*progress
                if b in m.away:
                    return -7.0 + .6*progress
                return 6.0 - min(10, dd) + .5*progress
            if minimizing:
                options = [b] + [q for _, q in m.adj[b]]
                # Likely threats first improve alpha-beta cutoffs.
                options.sort(key=lambda q: m.d(q, a), reverse=not attack)
                value = INF
                for q in options:
                    value = min(value, search(a, q, left-1, False, alpha, beta))
                    beta = min(beta, value)
                    if alpha >= beta:
                        break
                return value
            options = [a] + [q for _, q in m.adj[a]]
            options.sort(key=lambda q: goal_field.get(q, INF))
            value = -INF
            for q in options:
                if not attack and a in m.home and q in m.away:
                    continue
                value = max(value, search(q, b, left-1, True, alpha, beta))
                alpha = max(alpha, value)
                if alpha >= beta:
                    break
            return value
        return search(p, enemy, depth, enemy_turn, -INF, INF)

    def choose_action(self, game_state):
        self.deadline = perf_counter()+self.TURN_BUDGET
        s = game_state
        legal = list(s.get_legal_actions(self.index))
        if not legal:
            return Directions.STOP
        if len(legal) == 1:
            return legal[0]
        own = s.get_agent_state(self.index)
        raw = own.get_position()
        if raw is None:
            return legal[0]
        # A frightened ghost may be between tiles. Let the game engine finish
        # that movement instead of planning from the wrong grid coordinate.
        if any(abs(v-round(v)) > .001 for v in raw):
            direction = own.configuration.direction
            return direction if direction in legal else legal[0]
        p = self.maze.snap(raw)
        if p is None:
            return legal[0]
        m = self.maze
        self.history.append(p)
        self.planned_first = None
        self.capsules = set(self.get_capsules(s))
        self.observe(s)
        self.threat_maps(s)
        remaining = max(0, (s.data.timeleft+3)//s.get_num_agents())
        score = self.score(s)
        mode = self.role(s, p, remaining, score)
        if mode == 'defend':
            goal = self.defensive_goal(s, p)
            targets = [goal]
            field = self.route_field(targets, defensive=p in m.home,
                                     scared=own.scared_timer > 0)
            returning = p in m.away
        else:
            targets, field, returning = self.offensive_goal(s, p, remaining, score)
            goal = min(targets, key=lambda q: m.d(p, q)) if targets else p
        self.goal, self.mode = goal, mode
        self.shared['intentions'][self.index] = (mode, goal)

        # Evaluate actual engine successors first; no simulated root move can
        # invent food, a capture or a deposit not supported by the engine.
        enemies = [(i, self.pos(s, i)) for i in self.opponents]
        values = []
        for action in legal:
            if values and perf_counter() >= self.deadline-.015:
                break
            nxt = s.generate_successor(self.index, action)
            state = nxt.get_agent_state(self.index)
            q = self.maze.snap(state.get_position())
            if q is None:
                continue
            delta = state.num_returned-own.num_returned
            collected = state.num_carrying + delta-own.num_carrying
            took_capsule = len(self.get_capsules(nxt)) < len(self.capsules)
            # A respawn may occasionally be one square away, so also check
            # whether the old load disappeared without being deposited.
            dx, dy = next(((dx, dy) for a, dx, dy in MOVES if a == action), (0, 0))
            speed = .5 if own.scared_timer > 0 and not own.is_pacman else 1.0
            expected = (raw[0]+dx*speed, raw[1]+dy*speed)
            dead = (collected < 0 or manhattan(raw, state.get_position()) > 1.01 or
                    (q == m.snap(self.start) and manhattan(expected, state.get_position()) > .51))
            captures = 0
            for i, epos in enemies:
                if epos is None:
                    continue
                old_e = s.get_agent_state(i)
                new_e = nxt.get_agent_state(i)
                if old_e.is_pacman and not new_e.is_pacman:
                    captures += 1 + .4*old_e.num_carrying
            if dead:
                value = -500 - 50*own.num_carrying
            else:
                base = field.get(q, 2.0*m.d(q, goal)+self.step_risk(q))
                value = -min(200.0, base)
                value += 20*delta + 2.4*max(0, collected) + 11*took_capsule
                value += 28*captures
                if mode == 'defend' and p in m.home and state.is_pacman:
                    value -= 200
                if state.is_pacman and not took_capsule:
                    d = self.danger(q)
                    if d <= 1:
                        value -= 65+10*state.num_carrying
                    elif d <= 2:
                        value -= 10+2*state.num_carrying
                    value -= .6*self.step_risk(q)
                if mode == 'defend' and own.scared_timer > 0:
                    value -= 9*max(0, 3-self.invader_distance.get(q, INF))
                if action == self.planned_first:
                    value += .65
                if mode == 'attack':
                    # The oscillation penalty is weak enough not to override a
                    # real retreat, and is removed when an immediate threat exists.
                    if not returning and self.danger(q) > 3:
                        value -= .25*self.history.count(q)
                    if action == Directions.STOP:
                        value -= 1.6
                elif action == Directions.STOP and q != goal:
                    value -= .8
                if action == Directions.REVERSE.get(own.configuration.direction):
                    value -= .09
            values.append([value, action, q, dead, took_capsule, captures, delta])

        if not values:
            return legal[0]
        values.sort(key=lambda v: v[0], reverse=True)
        # Local adversarial search only when it can change the decision. Work
        # is bounded per action and by the deadline, with a legal fallback.
        tactical = []
        if own.scared_timer <= 0:
            for i, epos in enemies:
                if epos is None:
                    continue
                e = s.get_agent_state(i)
                if e.scared_timer <= 0 and m.d(p, epos) <= 6:
                    if (mode == 'attack' and not e.is_pacman) or (mode == 'defend' and e.is_pacman):
                        tactical.append((m.d(p, epos), epos))
        if tactical and perf_counter() < self.deadline-.06:
            tactical.sort()
            # Compare every legal root at identical depth. If a pass runs out
            # of time, keep the previous complete pass (iterative deepening).
            baseline = [v[0] for v in values]
            final = baseline[:]
            for depth in (3, 5, 7):
                if perf_counter() >= self.deadline-.035:
                    break
                estimates = []
                for v in values:
                    base, action, q, dead, cap, captured, deposited = v
                    if perf_counter() >= self.deadline-.02:
                        break
                    if dead or cap or captured or deposited:
                        estimates.append(base)
                        continue
                    outcomes = [self.local_minimax(q, ep, field, mode == 'attack',
                                                   own.num_carrying, depth)
                                for _, ep in tactical[:2]]
                    worst = min(outcomes)
                    # Death dominates strategic preference; a mere tactical
                    # advantage is deliberately lower than a banked point.
                    bonus = worst*1.5 if abs(worst) >= 70 else worst*.65
                    estimates.append(base + bonus)
                if len(estimates) == len(values) and perf_counter() < self.deadline-.012:
                    final = estimates
                else:
                    break
            return values[max(range(len(values)), key=lambda k: final[k])][1]
        return values[0][1]


# Preserve the names accepted by the original tournament entry point. Both
# agents use the same planning system, but have different defensive biases.
class OffensiveReflexAgent(StrategicAgent):
    preferred_defender = False


class DefensiveReflexAgent(StrategicAgent):
    preferred_defender = True
