"""Policy network for tactical action selection."""

from dataclasses import dataclass
from typing import Optional
import random
import numpy as np

from .state import GameState
from .tasks import Task, TaskType


# Actions available in Pokemon Red
ACTIONS = ["a", "b", "start", "select", "up", "down", "left", "right", "none"]
ACTION_TO_IDX = {a: i for i, a in enumerate(ACTIONS)}
IDX_TO_ACTION = {i: a for i, a in enumerate(ACTIONS)}

# State-vector slot layout. The base semantic features occupy 0..31; the spatial
# feature patches live in the tail. state_dim must be large enough to hold every
# enabled patch - 128 leaves room for all of them plus growth (the historical 64
# only fit the base + collision grid).
OBSTACLE_OFFSET = 32   # 5x5 local collision grid -> 32..56
BEARING_OFFSET = 57    # goal bearing (dx, dy, dist) -> 57..59
VISITED_OFFSET = 60    # 5x5 local visited patch -> 60..84

# The visited patch is SCALED down before it enters the network. The collision
# grid is safe unscaled because walls are genuinely sparse, but visited tiles
# grow DENSE as the agent explores a pocket, and a dense 25-cell all-1 patch
# dominated the hidden layer (~0.5 vs ~0.3 for the position features) and froze
# the policy - the same failure that a dense walkability patch caused. Scaling
# caps the worst-case contribution below the position signal; the network can
# still learn to weight it up if it is useful, so no information is lost.
VISITED_SCALE = 0.3


@dataclass
class Experience:
    """Single experience tuple for training."""
    state_encoding: np.ndarray
    task_encoding: np.ndarray
    action: int
    reward: float
    next_state_encoding: np.ndarray
    done: bool


class PolicyNetwork:
    """Simple MLP policy network.

    For MVP, this is a basic implementation. Can be swapped for
    more sophisticated architectures later.
    """

    def __init__(
        self,
        state_dim: int = 64,
        task_dim: int = 32,
        hidden_dim: int = 128,
        learning_rate: float = 1e-3,
        normalize_advantage: bool = False,
        gamma: float = 0.99,
        n_step: int = 1,
        use_value_baseline: bool = False,
        value_coef: float = 0.5,
        use_collision_grid: bool = False,
        use_visited_grid: bool = False,
        use_goal_bearing: bool = False,
    ):
        self.use_collision_grid = use_collision_grid
        self.use_visited_grid = use_visited_grid
        self.use_goal_bearing = use_goal_bearing
        self.state_dim = state_dim
        self.task_dim = task_dim
        self.hidden_dim = hidden_dim
        self.learning_rate = learning_rate
        self.normalize_advantage = normalize_advantage
        self.gamma = gamma
        self.n_step = max(1, int(n_step))
        self.use_value_baseline = use_value_baseline
        self.value_coef = value_coef
        self.num_actions = len(ACTIONS)

        # Experience buffer
        self.experiences: list[Experience] = []
        self.max_buffer_size = 10000

        # Initialize weights (simple numpy implementation for MVP)
        self._init_weights()

    def _init_weights(self):
        """Initialize network weights."""
        input_dim = self.state_dim + self.task_dim

        # Simple 2-layer MLP
        self.w1 = np.random.randn(input_dim, self.hidden_dim) * 0.1
        self.b1 = np.zeros(self.hidden_dim)
        self.w2 = np.random.randn(self.hidden_dim, self.num_actions) * 0.1
        self.b2 = np.zeros(self.num_actions)

        # Value head V(s): shares the hidden trunk (w1, b1) with the policy and
        # maps it to a single state-value scalar. Always allocated so the
        # attribute exists (save/load and A/B toggling stay simple); it is only
        # trained and consulted when use_value_baseline is on.
        self.w_v = np.random.randn(self.hidden_dim) * 0.1
        self.b_v = 0.0

    def encode_state(self, state: GameState) -> np.ndarray:
        """Encode game state into a fixed-size vector, all features in [0, 1].

        The divisors are Red-era constants that did not survive the port.
        map_id in FireRed is (bank << 8 | num), so map_id / 255 ranged up to
        about 42 - Pallet Town alone encoded as 3.01 - while every other
        feature sat under 1. With w1 initialised at 0.1 * randn, that one
        input dominated the first layer and effectively made the policy a
        function of which map it was on, scaled arbitrarily.

        Bank and number are now separate features, which is also more
        meaningful than their packed integer: bank groups related maps
        (bank 3 is the overworld towns and routes, bank 4 the Pallet Town
        interiors), so nearby values genuinely mean related places, whereas
        the packed id jumps by 256 between neighbours.

        Coordinates divide by 64 rather than 255: FireRed maps are tens of
        tiles across, so /255 compressed the agent's whole position range
        into roughly [0, 0.18] and wasted most of the input's dynamic range.
        """
        encoding = np.zeros(self.state_dim)

        # Location. Bank and number separately, both in [0, 1].
        encoding[0] = min(state.map_bank / 42.0, 1.0)
        encoding[1] = min(state.map_num / 128.0, 1.0)
        encoding[2] = min(state.player_x / 64.0, 1.0)
        encoding[3] = min(state.player_y / 64.0, 1.0)

        # Party info (up to 6 Pokemon), 4 features each -> indices 4..27.
        for i, pokemon in enumerate(state.party[:6]):
            base = 4 + i * 4
            # Gen 3 species indices run to 412, not 255.
            encoding[base] = min(pokemon.species_id / 412.0, 1.0)
            encoding[base + 1] = min(pokemon.level / 100.0, 1.0)
            encoding[base + 2] = pokemon.hp_fraction
            encoding[base + 3] = 1.0  # slot occupied

        # Progress
        encoding[28] = state.badge_count / 8.0
        encoding[29] = min(state.money / 100000.0, 1.0)
        encoding[30] = 1.0 if state.in_battle else 0.0
        encoding[31] = len(state.party) / 6.0

        # Indices 32..63 were unused zeros. When the collision grid is on, the
        # local walkability patch (25 values at radius 2) goes here, giving the
        # policy the local wall structure it otherwise lacks entirely. Written
        # from index 32 up; a 5x5 patch fills 32..56 and leaves 57..63 free for
        # a future bearing/history feature. Values are already 0/1, so the unit
        # range invariant holds. Off by default -> these stay zero, identical to
        # the pre-feature encoding.
        if self.use_collision_grid and state.local_obstacles is not None:
            grid = state.local_obstacles
            n = min(len(grid), self.state_dim - OBSTACLE_OFFSET)
            encoding[OBSTACLE_OFFSET:OBSTACLE_OFFSET + n] = grid[:n]

        # Local memory patch: which nearby tiles have already been visited this
        # run. Lets the policy tell explored ground from unexplored and stop
        # re-treading - the "what have I done already" signal. The harness fills
        # state.local_visited from its running visited-set; 1.0 = visited.
        if self.use_visited_grid and state.local_visited is not None:
            vis = state.local_visited
            n = min(len(vis), self.state_dim - VISITED_OFFSET)
            encoding[VISITED_OFFSET:VISITED_OFFSET + n] = [
                v * VISITED_SCALE for v in vis[:n]
            ]

        # Goal bearing: a unit step toward the next objective's map (dx, dy)
        # plus an availability flag, at slots 57..59. Shifted from [-1,1] to
        # [0,1] to keep the state vector's unit-range invariant; each cardinal
        # direction maps to a distinct (bx, by), and (0.5, 0.5, 0.0) is the
        # neutral "no known route" value.
        if self.use_goal_bearing and state.bearing is not None:
            dx, dy, avail = state.bearing
            encoding[BEARING_OFFSET] = (dx + 1.0) / 2.0
            encoding[BEARING_OFFSET + 1] = (dy + 1.0) / 2.0
            encoding[BEARING_OFFSET + 2] = avail

        return encoding

    def encode_task(self, task: Optional[Task]) -> np.ndarray:
        """Encode task into fixed-size vector."""
        encoding = np.zeros(self.task_dim)

        if task is None:
            return encoding

        # Task type one-hot
        task_types = ["navigate", "catch", "train", "battle", "buy", "use_item"]
        if task.type.value in task_types:
            encoding[task_types.index(task.type.value)] = 1.0

        # Simple hash of target for now
        target_hash = hash(task.target.lower()) % 1000
        encoding[10] = target_hash / 1000.0

        return encoding

    def select_action(
        self,
        state: GameState,
        task: Optional[Task],
        epsilon: float = 0.1,
        exclude: Optional[set[str]] = None,
    ) -> str:
        """Select action using epsilon-greedy policy.

        `exclude` masks actions out of both the exploration and greedy
        branches without changing the network's output shape, so weights stay
        compatible. Used to drop START/SELECT, which open menus that block
        movement until dismissed - measured stuck streaks of 70+ steps.
        """
        exclude = exclude or set()
        if random.random() < epsilon:
            # Bias exploration toward movement (70% movement, 30% other)
            if random.random() < 0.7:
                return random.choice(["up", "down", "left", "right"])
            other = [a for a in ["a", "b", "start", "select", "none"] if a not in exclude]
            return random.choice(other) if other else "b"

        state_enc = self.encode_state(state)
        task_enc = self.encode_task(task)
        x = np.concatenate([state_enc, task_enc])

        # Forward pass
        h = np.maximum(0, x @ self.w1 + self.b1)  # ReLU
        logits = h @ self.w2 + self.b2

        # Softmax
        exp_logits = np.exp(logits - np.max(logits))
        probs = exp_logits / exp_logits.sum()

        # Mask excluded actions and renormalise, rather than resampling.
        if exclude:
            for a in exclude:
                idx = ACTION_TO_IDX.get(a)
                if idx is not None:
                    probs[idx] = 0.0
            total = probs.sum()
            if total <= 0:
                return "b"
            probs = probs / total

        # Sample from distribution
        action_idx = np.random.choice(len(ACTIONS), p=probs)
        return IDX_TO_ACTION[action_idx]

    def get_action_probs(self, state: GameState, task: Optional[Task]) -> np.ndarray:
        """Get action probabilities for given state and task."""
        state_enc = self.encode_state(state)
        task_enc = self.encode_task(task)
        x = np.concatenate([state_enc, task_enc])

        h = np.maximum(0, x @ self.w1 + self.b1)
        logits = h @ self.w2 + self.b2

        exp_logits = np.exp(logits - np.max(logits))
        return exp_logits / exp_logits.sum()

    def store_experience(self, exp: Experience):
        """Store experience in buffer, trimming to a bound amortised O(1).

        The trim rebuilds the whole list (`experiences[-max:]`), so doing it on
        every step once the buffer is full is O(n) per step - about a billion
        element copies over a 100k-step run. Instead let the buffer overrun by
        25% and trim in one pass, which is O(1) amortised. Sampling in
        train_step is uniform over whatever is present, and n-step returns read
        `len(self.experiences)` dynamically, so a transiently larger buffer is
        harmless - it just keeps slightly more recent history samplable.
        """
        self.experiences.append(exp)
        if len(self.experiences) >= self.max_buffer_size * 5 // 4:
            self.experiences = self.experiences[-self.max_buffer_size:]

    def _n_step_return(self, i: int) -> float:
        """Discounted return over the n_step window starting at buffer index i.

        The buffer is append-ordered and truncated from the front, so a slice
        forward from i is the actual trajectory that followed that action.
        There are no episode boundaries to stop at - `done` is never set and
        reset_episode() is never called - so the window is simply truncated at
        the end of the buffer.
        """
        g = 0.0
        discount = 1.0
        for exp in self.experiences[i:i + self.n_step]:
            g += discount * exp.reward
            discount *= self.gamma
            # Stop at an episode boundary. The single-process buffer is one
            # continuous trajectory and never sets `done`, so this is a no-op
            # there. The vectorized buffer, though, interleaves fixed-size
            # chunks from N workers, so experiences that are adjacent in the
            # buffer are usually from DIFFERENT worker trajectories - reading a
            # multi-step return straight across that seam would sum rewards from
            # an unrelated rollout. Each worker marks its chunk's last step
            # `done`, and truncating here keeps every n-step return within one
            # worker's contiguous chunk. (At n_step=1 this never triggers.)
            if exp.done:
                break
        return g

    def train_step(self, batch_size: int = 32) -> float | None:
        """Perform one training step.

        Returns the mean batch loss (which may be NEGATIVE - it is
        -log pi(a) * advantage, and advantage is routinely negative because
        step_cost makes most returns negative), or None if there was not yet
        enough history to train. Callers must distinguish None ("did not
        train") from a real loss value, not treat `loss > 0` as "trained".
        """
        if len(self.experiences) < batch_size:
            return None  # not enough history to train yet

        # Sample INDICES, not objects: the credit assigned to an action is the
        # discounted return of what followed it, which needs the action's
        # position in the trajectory. With n_step=1 this reduces exactly to
        # the immediate reward, which is what this used to do - and which
        # meant an action was never credited for a milestone it caused a few
        # steps later. Navigation rewards are almost entirely delayed like
        # that: the turn that enters a doorway pays out on the step after.
        usable = len(self.experiences)
        idxs = random.sample(range(usable), batch_size)
        batch = [(i, self.experiences[i]) for i in idxs]
        returns = {i: self._n_step_return(i) for i in idxs}

        # Optional advantage normalisation. Unit-test rewards are wildly
        # unequal in magnitude (a milestone pays +15, a step penalty -1), and
        # the update step scales linearly with the advantage, so a single
        # milestone can move the logits further than hundreds of ordinary
        # steps. Centring on the batch mean also gives the "did better than
        # usual" signal that raw reward lacks. This matters more with n_step>1,
        # since a return sums up to n rewards and is correspondingly larger.
        baseline = scale = None
        if self.normalize_advantage:
            rewards = np.array(list(returns.values()), dtype=float)
            baseline = float(rewards.mean())
            scale = float(rewards.std())
            if scale < 1e-6:
                scale = None  # degenerate batch; centre only

        total_loss = 0.0
        for i, exp in batch:
            x = np.concatenate([exp.state_encoding, exp.task_encoding])

            # Forward
            h = np.maximum(0, x @ self.w1 + self.b1)
            logits = h @ self.w2 + self.b2
            exp_logits = np.exp(logits - np.max(logits))
            probs = exp_logits / exp_logits.sum()

            # REINFORCE gradient.
            #
            # d(log pi(a))/d(logits) = onehot(a) - probs, so for the loss
            # L = -advantage * log pi(a) the descent gradient is
            #     dL/d(logits) = advantage * (probs - onehot(a))
            # and the weight update below is `w -= lr * grad`.
            #
            # This previously multiplied by -advantage, yielding the negation
            # of dL/d(logits), which the subtractive update then turned into
            # gradient ASCENT on the loss - the network was trained to
            # MINIMISE reward. Measured on a fixed state/action pair: 20 train
            # steps at reward +1.0 drove P(action) 0.107 -> 0.000, and at
            # reward -1.0 drove it 0.107 -> 0.848. This is why every run's
            # reward declined with epsilon pinned at its floor, and why
            # movement (the main source of Tier 1 reward) collapsed.
            # Advantage. With a value baseline the advantage is the state-
            # dependent return - V(s); the value head is detached here (treated
            # as a constant for the policy gradient) and trained separately by
            # its own regression below. Without it, fall back to the raw return
            # and the optional batch-global centring. The two are mutually
            # exclusive: a learned baseline supersedes the batch mean, so the
            # normalize_advantage centring is skipped when the value head is on.
            value = float(h @ self.w_v + self.b_v)
            if self.use_value_baseline:
                advantage = returns[i] - value
            else:
                advantage = returns[i]
                if baseline is not None:
                    advantage -= baseline
                if scale is not None:
                    advantage /= scale

            grad_logits = probs.copy()
            grad_logits[exp.action] -= 1
            grad_logits *= advantage

            # Backward (simplified)
            grad_w2 = np.outer(h, grad_logits)
            grad_b2 = grad_logits

            grad_h = grad_logits @ self.w2.T

            # Value-head regression, minimising (V(s) - return)^2. Its gradient
            # flows into the value head AND back into the shared hidden trunk,
            # so grad_h accumulates both signals before the ReLU backward. The
            # value_coef weights how hard the shared trunk is pulled toward
            # predicting returns versus improving the policy.
            grad_w_v = grad_b_v = None
            if self.use_value_baseline:
                v_grad = self.value_coef * (value - returns[i])  # d/dV of coef*(V-G)^2 up to the 2
                grad_w_v = v_grad * h
                grad_b_v = v_grad
                grad_h = grad_h + v_grad * self.w_v

            grad_h[h <= 0] = 0  # ReLU backward (after both heads contribute)

            grad_w1 = np.outer(x, grad_h)
            grad_b1 = grad_h

            # Update weights
            self.w1 -= self.learning_rate * grad_w1
            self.b1 -= self.learning_rate * grad_b1
            self.w2 -= self.learning_rate * grad_w2
            self.b2 -= self.learning_rate * grad_b2
            if self.use_value_baseline:
                self.w_v -= self.learning_rate * grad_w_v
                self.b_v -= self.learning_rate * grad_b_v

            total_loss += -np.log(probs[exp.action] + 1e-8) * advantage

        return total_loss / batch_size

    def get_weights(self) -> dict:
        """Snapshot the weights as plain arrays, for broadcasting to actor
        processes in the vectorized trainer. Copies so the receiver cannot
        mutate the learner's live weights through a shared buffer.
        """
        return {
            "w1": self.w1.copy(),
            "b1": self.b1.copy(),
            "w2": self.w2.copy(),
            "b2": self.b2.copy(),
            "w_v": self.w_v.copy(),
            "b_v": self.b_v,
        }

    def set_weights(self, weights: dict):
        """Overwrite the weights from a get_weights() snapshot. Used by actor
        workers to sync to the learner's current policy each round; the worker
        only ever acts, never trains, so it just adopts the broadcast wholesale.
        """
        self.w1 = weights["w1"]
        self.b1 = weights["b1"]
        self.w2 = weights["w2"]
        self.b2 = weights["b2"]
        if "w_v" in weights:
            self.w_v = weights["w_v"]
            self.b_v = weights["b_v"]

    def save(self, path: str):
        """Save network weights."""
        np.savez(
            path,
            w1=self.w1,
            b1=self.b1,
            w2=self.w2,
            b2=self.b2,
            w_v=self.w_v,
            b_v=self.b_v,
            # Persist everything that changes INFERENCE so the policy is
            # evaluated exactly as trained, regardless of the eval harness's
            # config. state_dim/task_dim size the encoding (a dim-128 policy
            # loaded into a dim-64 harness would otherwise mismatch w1 and
            # crash); the grid/visited flags decide which tail patches are
            # written (a feature-trained policy has real weights there that
            # would be fed zeros if the flag were off). The value baseline is
            # training-only (select_action never reads V), so it is not saved.
            state_dim=self.state_dim,
            task_dim=self.task_dim,
            use_collision_grid=self.use_collision_grid,
            use_visited_grid=self.use_visited_grid,
            use_goal_bearing=self.use_goal_bearing,
        )

    def load(self, path: str):
        """Load network weights.

        The value head (w_v/b_v) is optional: policies saved before the value
        baseline existed have only w1/b1/w2/b2, so those keys are loaded only
        when present and the freshly-initialised value head is kept otherwise.
        Nothing consults the value head unless use_value_baseline is on, so an
        old policy still evaluates identically.
        """
        data = np.load(path)
        self.w1 = data["w1"]
        self.b1 = data["b1"]
        self.w2 = data["w2"]
        self.b2 = data["b2"]
        if "w_v" in data.files:
            self.w_v = data["w_v"]
            self.b_v = float(data["b_v"])
        # Restore everything that shapes inference so eval matches training.
        if "state_dim" in data.files:
            self.state_dim = int(data["state_dim"])
        if "task_dim" in data.files:
            self.task_dim = int(data["task_dim"])
        if "use_collision_grid" in data.files:
            self.use_collision_grid = bool(data["use_collision_grid"])
        if "use_visited_grid" in data.files:
            self.use_visited_grid = bool(data["use_visited_grid"])
        if "use_goal_bearing" in data.files:
            self.use_goal_bearing = bool(data["use_goal_bearing"])
