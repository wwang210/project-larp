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
    ):
        self.state_dim = state_dim
        self.task_dim = task_dim
        self.hidden_dim = hidden_dim
        self.learning_rate = learning_rate
        self.normalize_advantage = normalize_advantage
        self.gamma = gamma
        self.n_step = max(1, int(n_step))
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

        # Indices 32..63 are unused. They are harmless zeros rather than a
        # bug - the weights on them simply never receive gradient - but they
        # are the obvious place to put movement history or a target bearing
        # if this encoding is extended.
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
            grad_h[h <= 0] = 0  # ReLU backward

            grad_w1 = np.outer(x, grad_h)
            grad_b1 = grad_h

            # Update weights
            self.w1 -= self.learning_rate * grad_w1
            self.b1 -= self.learning_rate * grad_b1
            self.w2 -= self.learning_rate * grad_w2
            self.b2 -= self.learning_rate * grad_b2

            total_loss += -np.log(probs[exp.action] + 1e-8) * advantage

        return total_loss / batch_size

    def save(self, path: str):
        """Save network weights."""
        np.savez(
            path,
            w1=self.w1,
            b1=self.b1,
            w2=self.w2,
            b2=self.b2,
        )

    def load(self, path: str):
        """Load network weights."""
        data = np.load(path)
        self.w1 = data["w1"]
        self.b1 = data["b1"]
        self.w2 = data["w2"]
        self.b2 = data["b2"]
