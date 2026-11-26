# my_team.py
# ---------------
# Licensing Information: Please do not distribute or publish solutions to this
# project. You are free to use and extend these projects for educational
# purposes. The Pacman AI projects were developed at UC Berkeley, primarily by
# John DeNero (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# For more info, see http://inst.eecs.berkeley.edu/~cs188/sp09/pacman.html

"""Progress-first capture-the-flag team: graph search, belief tracking and engine-based tactical minimax.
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
               'StrategicAgent': TournamentAgent}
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








class TournamentAgent(StrategicAgent):
    """Progress-first planner with an engine-validated tactical safety layer.

    Static BFS distances are a relaxed heuristic. Reverse UCS supplies a
    consistent cost-to-go for a selected objective. A finite two-ply
    adversarial check uses actual game successors, not an abstract collision
    model. All policy decisions use the current observation.
    """
    TURN_BUDGET = .55

    def register_initial_state(self, game_state):
        super().register_initial_state(game_state)
        self.stall_goal = None
        self.stall_ticks = 0
        self.last_progress = None
        self.avoid = {}
        self.turn = 0

    def role(self, s, p, remaining, score):
        own = s.get_agent_state(self.index)
        mate = s.get_agent_state(self.partner)
        invaders = [i for i in self.opponents if s.get_agent_state(i).is_pacman]
        # Maintain a reliable defensive anchor rather than sending both
        # players deep into enemy territory at the beginning of a match.
        if self.preferred_defender:
            if own.is_pacman and own.num_carrying:
                return 'attack'
            if invaders or score >= 0 or remaining < 35:
                return 'defend'
            # When behind, only raid if no enemy is presently invading.
            return 'attack'
        if own.is_pacman or own.num_carrying:
            return 'attack'
        if invaders and (mate.is_pacman or mate.scared_timer > 3):
            if any(self.pos(s, i) is not None and
                   self.maze.d(p, self.pos(s, i)) <= 5 for i in invaders):
                return 'defend'
        if score > 0 and remaining <= 18:
            return 'defend'
        return 'attack'

    def step_risk(self, p, step=1):
        # Only a small soft planning cost for unseen ghosts. Never turn a
        # probable hidden threat into an impassable wall.
        if p in self.maze.home:
            return 0.0
        d = self.danger(p)
        cost = {0: 16., 1: 11., 2: 4., 3: 1.5, 4: .5}.get(d, 0.)
        cost += .65*self.hidden_risk[p]
        trap = self.maze.traps.get(p)
        if trap:
            exit_p, depth = trap
            if self.danger(exit_p) <= depth+2:
                cost += min(6., depth*1.25)
        return cost

    def defensive_goal(self, s, p):
        m = self.maze
        own = s.get_agent_state(self.index)
        self.invader_distance = {}
        if p in m.away:
            return min(m.gates or [self.start], key=lambda q: m.d(p,q))
        inv = []
        for i in self.opponents:
            e = s.get_agent_state(i)
            if not e.is_pacman:
                continue
            q = self.pos(s, i)
            if q is not None:
                inv.append((q, e.num_carrying))
                for r, d in m.distances(q).items():
                    self.invader_distance[r] = min(d,self.invader_distance.get(r,INF))
        if inv:
            q, carry = min(inv,key=lambda t:m.d(p,t[0])-.7*t[1])
            if own.scared_timer > 0:
                return min(m.home,key=lambda r: abs(m.d(r,q)-4)*2+.65*m.d(p,r)
                           + 8*max(0,3-m.d(r,q)))
            # Only camp an interception when a loaded invader is actually
            # within a few moves of its exit; otherwise pursue.
            gates=sorted(m.gates,key=lambda g:m.d(q,g))
            if gates and carry >= 2 and m.d(q,gates[0]) <= 4:
                g=gates[0]
                if m.d(p,g) < m.d(q,g):
                    return g
            return q
        hidden = [(q,w) for i in self.opponents if s.get_agent_state(i).is_pacman
                  for q,w in self.beliefs.get(i,{}).items() if q in m.home]
        if hidden:
            candidates = sorted(hidden,key=lambda t:-t[1])[:16]
            return max(candidates,key=lambda t:t[1]/(2+m.d(p,t[0])))[0]
        # Patrol near the frontier, focusing on routes into defended food.
        defended=self.last_food | self.last_caps
        gates=m.gates or [self.start]
        def patrol_value(g):
            return sum(1/(3+m.d(g,q)) for q in defended)-.04*m.d(p,g)
        ordered=sorted(gates,key=patrol_value,reverse=True)
        if p == ordered[0] and len(ordered)>1 and self.turn%12 < 5:
            return ordered[1]
        return ordered[0]

    def offensive_goal(self,s,p,remaining,score):
        m=self.maze
        own=s.get_agent_state(self.index)
        carry=own.num_carrying
        food=set(self.get_food(s).as_list())
        self.capsules=set(self.get_capsules(s))
        home_d=m.hd(p)
        frightened=min((s.get_agent_state(i).scared_timer for i in self.opponents),default=0)
        if not own.is_pacman or not carry:
            self.retreat=False
        threshold=5 if frightened>home_d+10 else 3
        if score < -5 and remaining < 70:
            threshold=5
        if carry and (carry>=threshold or self.danger(p)<=3 or
                      remaining<=home_d+6 or len(food)<=2 or
                      (score<=0<score+carry and remaining<45)):
            self.retreat=True
        if self.retreat or not food:
            goals=m.gates or [self.start]
            return goals,self.route_field(goals),True

        near=sorted(food,key=lambda q:m.d(p,q))[:10]
        candidates=list(dict.fromkeys(near+sorted(self.capsules)))
        mate=self.pos(s,self.partner)
        intent=self.shared['intentions'].get(self.partner)
        other=intent[1] if intent and intent[0]=='attack' else None
        best=-float('inf')
        goal=near[0]
        for q in candidates:
            if perf_counter()>=self.deadline-.07:
                break
            cost,first=self.astar(p,q)
            if cost>=INF:
                continue
            d=m.d(p,q)
            cap=q in self.capsules
            density=sum(1/(1+m.d(q,r)) for r in food if r!=q and m.d(q,r)<=4)
            reward=8+min(4,density)-.10*m.hd(q)
            if cap:
                reward=12 if frightened<5 else 4
                if self.danger(p)<=5 and frightened<5:
                    reward+=7
            if other==q:
                reward-=3
            if mate in m.away and not cap and m.d(mate,q)+2<d:
                reward-=1.5
            # Temporarily blacklist goals that caused a real oscillation.
            value=reward/(3+cost)-.035*self.step_risk(q)
            if self.avoid.get(q,0)>self.turn:
                value-=2.5
            if q==self.goal and self.mode=='attack':
                value+=.08
            if value>best:
                best,goal=value,q
        return [goal],self.route_field([goal]),False

    def engine_reply(self,s,nxt,own_before,action):
        """Worst immediate visible opponent reply in the official engine.

        Evaluate only opponents close enough to affect the move. Hidden
        configurations are never manufactured. Ignore an opponent that has
        already been captured by our move. This is depth-two local minimax,
        not full four-player minimax.
        """
        m=self.maze
        a=nxt.get_agent_state(self.index)
        p=self.pos(nxt,self.index)
        if p is None:
            return -500.
        worst=0.
        for i in self.opponents:
            if perf_counter()>=self.deadline-.025:
                break
            e=nxt.get_agent_state(i)
            q=self.pos(nxt,i)
            if q is None or m.d(p,q)>2:
                continue
            if not ((a.is_pacman and not e.is_pacman and e.scared_timer<=1)
                    or (not a.is_pacman and a.scared_timer>0 and e.is_pacman)):
                continue
            for reply in nxt.get_legal_actions(i):
                if perf_counter()>=self.deadline-.025:
                    break
                child=nxt.generate_successor(i,reply)
                b=child.get_agent_state(self.index)
                r=self.pos(child,self.index)
                if r is None:
                    continue
                death=(b.num_carrying<a.num_carrying and
                       b.num_returned==a.num_returned)
                if r!=p and r==m.snap(self.start):
                    death=True
                if a.is_pacman and not b.is_pacman and b.num_returned==a.num_returned:
                    death=True
                if death:
                    worst=min(worst,-125.-22*a.num_carrying)
                    break
        return worst

    def choose_action(self, s):
        self.deadline=perf_counter()+self.TURN_BUDGET
        self.turn+=1
        legal=list(s.get_legal_actions(self.index))
        if not legal:
            return Directions.STOP
        if len(legal)==1:
            return legal[0]
        own=s.get_agent_state(self.index)
        raw=own.get_position()
        if raw is None:
            return legal[0]
        if any(abs(v-round(v))>.001 for v in raw):
            a=own.configuration.direction
            return a if a in legal else legal[0]
        m=self.maze
        p=m.snap(raw)
        if p is None:
            return legal[0]
        self.history.append(p)
        self.capsules=set(self.get_capsules(s))
        self.observe(s)
        self.threat_maps(s)
        remaining=max(0,s.data.timeleft//s.get_num_agents())
        score=self.score(s)
        mode=self.role(s,p,remaining,score)
        # If we are oscillating without gaining points or food, switch
        # objective instead of repeatedly solving the same blocked route.
        progress=(own.num_carrying,own.num_returned,len(self.get_food(s).as_list()))
        if progress!=self.last_progress:
            self.stall_ticks=0
        elif len(self.history)>=8 and len(set(self.history))<=3:
            self.stall_ticks+=1
        else:
            self.stall_ticks=max(0,self.stall_ticks-1)
        self.last_progress=progress
        if self.stall_ticks>=4 and self.goal is not None and mode=='attack' and not self.retreat:
            self.avoid[self.goal]=self.turn+18
            self.stall_ticks=0
        if mode=='defend':
            goal=self.defensive_goal(s,p)
            targets=[goal]
            field=self.route_field(targets,defensive=p in m.home,scared=False)
            returning=p in m.away
        else:
            targets,field,returning=self.offensive_goal(s,p,remaining,score)
            goal=min(targets,key=lambda q:field.get(q,INF)+m.d(p,q))
        self.goal,self.mode=goal,mode
        self.shared['intentions'][self.index]=(mode,goal)

        ranked=[]
        for action in legal:
            nxt=s.generate_successor(self.index,action)
            state=nxt.get_agent_state(self.index)
            q=self.pos(nxt,self.index)
            if q is None:
                continue
            delta=state.num_returned-own.num_returned
            eaten=state.num_carrying+delta-own.num_carrying
            capsule=len(self.get_capsules(nxt))<len(self.capsules)
            dx,dy=next(((dx,dy) for a,dx,dy in MOVES if a==action),(0,0))
            speed=.5 if own.scared_timer>0 and not own.is_pacman else 1.
            expect=(raw[0]+dx*speed,raw[1]+dy*speed)
            dead=(eaten<0 or (q==m.snap(self.start) and
                             manhattan(expect,state.get_position())>.51) or
                  (own.is_pacman and not state.is_pacman and delta==0 and
                   q==m.snap(self.start) and expect!=state.get_position()))
            # No clipping of cost-to-go: that erased progress on long or
            # risky paths in the previous policy. Do not double-charge risk.
            value=-field.get(q,min((m.d(q,t) for t in targets),default=0)+2)
            value+=26*delta+3.0*max(0,eaten)+12*capsule
            if dead:
                value-=600+45*own.num_carrying
            if mode=='defend' and p in m.home and state.is_pacman:
                value-=400
            for i in self.opponents:
                before=s.get_agent_state(i)
                after=nxt.get_agent_state(i)
                if self.pos(s,i) is not None and before.is_pacman and not after.is_pacman:
                    value+=35+5*before.num_carrying
            if mode=='defend' and own.scared_timer>0:
                value-=8*max(0,3-self.invader_distance.get(q,INF))
            if mode=='attack' and not returning:
                value-=.12*self.history.count(q)
            if action==Directions.REVERSE.get(own.configuration.direction):
                value-=.06
            # No offensive STOP when a survivable moving alternative exists.
            if action==Directions.STOP:
                value-=2.5 if mode=='attack' else .35
            reply_risk=0.
            if not dead and not capsule:
                reply_risk=self.engine_reply(s,nxt,own,action)
                value+=reply_risk
            ranked.append((value,action,dead,reply_risk))
        if not ranked:
            return legal[0]
        if mode=='attack':
            moving=[v for v in ranked if v[1]!=Directions.STOP and not v[2]]
            # A stationary action is justified only when all available
            # moving actions are immediately fatal under the model.
            safe=[v for v in moving if v[3]==0.]
            if safe:
                ranked=safe
            elif moving:
                stop=[v for v in ranked if v[1]==Directions.STOP]
                if self.stall_ticks>=3 or not stop or any(v[3]<0 for v in stop):
                    ranked=moving
        if mode=='defend' and p!=goal:
            moving=[v for v in ranked if v[1]!=Directions.STOP and not v[2] and v[3]==0.]
            if moving and not own.scared_timer:
                ranked=moving
        return max(ranked,key=lambda v:v[0])[1]


class OffensiveReflexAgent(TournamentAgent):
    preferred_defender=False


class DefensiveReflexAgent(TournamentAgent):
    preferred_defender=True
