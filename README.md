# Mountain Car with Tile Coding

Linear value-function approximation over tile-coded features, trained with
semi-gradient SARSA, solving the classic Mountain Car control problem — no RL
libraries, just NumPy and Matplotlib.

## Why not a table?

Tabular RL methods store one value per state. That works when states are
discrete and few, but Mountain Car's state is a continuous pair
`(position, velocity)` with `position ∈ [-1.2, 0.6]` and
`velocity ∈ [-0.07, 0.07]`. There are uncountably many states, so a lookup
table can never see the "same" state twice: every visit lands on a fresh cell,
nothing generalizes, and learning never gets off the ground. You could
discretize, but a coarse grid loses precision exactly where the policy is
delicate, and a fine grid brings back the same curse — millions of cells,
almost all never visited.

Function approximation replaces the table with a parameterized function
`v(s; w)` (or `q(s, a; w)`). Updating the weights after visiting one state
also changes the value of *similar* states, so experience generalizes.

## Tile coding

Tile coding is the simplest useful feature construction for low-dimensional
continuous spaces:

1. Lay a grid ("tiling") of `n_bins × n_bins` tiles over the state box.
2. Stack `n_tilings` copies of that grid, each shifted by a fraction of a
   tile width (this project uses asymmetric offsets, shifting tiling *i* by
   `i` base units in position and `3i` in velocity, wrapped modulo one tile).
3. A state activates exactly one tile per tiling, giving a sparse **binary**
   feature vector with `n_tilings` ones out of
   `n_tilings × n_bins × n_bins` features.
4. The value function is linear in these features:
   `q(s, a) = Σ w[a, f]` over the active indices `f`.

The overlapping offsets are the whole trick: nearby states share most active
tiles (broad generalization), while the staggered grids resolve differences
much finer than a single tile (effective resolution ≈ tile width / number of
tilings). And because a linear function of binary features is just a sum of a
few weights, both evaluation and gradient updates are trivially cheap.

## Semi-gradient vs. true gradient

Both learners here minimize a squared error between an estimate and a target,
but they differ in what the target is and how honestly the gradient is taken:

- **Gradient Monte Carlo** (implemented as *prediction*, i.e. policy
  evaluation): after each complete episode, every visited state's value is
  nudged toward the full observed return `G_t`. Since `G_t` is a sample that
  does not depend on the weights, this is a genuine stochastic-gradient step.
- **Semi-gradient SARSA** (control): the target is bootstrapped,
  `r + γ·q(s', a'; w)` — it *contains the weights being learned*. The update
  differentiates only through the estimate `q(s, a; w)` and treats the target
  as a constant. Half the gradient is deliberately ignored, hence
  "**semi**-gradient". This sacrifices true-gradient convergence guarantees
  but learns from every step instead of waiting for episode ends, and in
  practice (with on-policy sampling and linear features) it is stable and
  much faster.

## What the demo shows

The car's engine is too weak to drive straight up the right hill; the only
route to the goal (`position ≥ 0.5`) is to back up the left slope and swing
across with momentum. Reward is −1 per step, so the learned negative value
function is a "cost-to-go" surface with the characteristic spiral shape over
(position, velocity). Watching semi-gradient SARSA over tile codes learn this
in a few hundred short episodes is the canonical demonstration that linear
methods plus good features go a long way.

The canonical treatment of all of this is Sutton & Barto,
*Reinforcement Learning: An Introduction* (2nd ed.), chapters 9–10:
<http://incompleteideas.net/book/the-book-2nd.html>.

## Code map

| File | What it does |
| --- | --- |
| `env.py` | `MountainCar` environment: classic dynamics, −1 reward per step, goal at position ≥ 0.5, seedable random resets. |
| `tiles.py` | `TileCoder`: 8 offset 8×8 tilings over the 2D state box; maps a state to one active feature index per tiling (512 features total by default). |
| `agents.py` | `SemiGradientSarsa` (ε-greedy control, bootstrapped semi-gradient updates) and `GradientMonteCarloPolicyEval` (true-gradient MC prediction of `v` under a fixed policy). |
| `train.py` | Entry point: trains SARSA for 300 episodes, saves `learning_curve.png`, runs 50 episodes of MC evaluation under the greedy policy, saves `cost_to_go.png`, then reports mean steps over 5 greedy episodes. |
| `requirements.txt` | NumPy and Matplotlib. |
| `.gitignore` | Caches, artifacts, and generated PNGs. |

## Training loop

```mermaid
flowchart TD
    ENV[MountainCar env<br/>pos, vel dynamics] -->|state s| TC[TileCoder<br/>8 tilings, 8x8 bins]
    TC -->|active feature indices| Q[Linear Q<br/>weights: n_actions x n_features]
    Q -->|epsilon-greedy action a| ENV
    ENV -->|reward r, next state s'| SARSA[Semi-gradient SARSA update<br/>w += alpha * delta on active tiles<br/>delta = r + gamma * q_s'a' - q_sa]
    SARSA -->|updated weights| Q

    Q -->|learned greedy policy| MC[Gradient MC policy evaluation<br/>50 episodes, full-return targets]
    TC --> MC
    Q --> P1[learning_curve.png<br/>steps per episode, log y]
    MC --> P2[cost_to_go.png<br/>-max_a q and -v surfaces]
```

## Run it

```bash
pip install -r requirements.txt
python train.py
```

Runs headless (Matplotlib `Agg` backend) in well under a minute on a laptop
CPU. It prints periodic progress (episode, steps, running-average steps) and
produces:

- **`learning_curve.png`** — steps to goal per episode on a log-scale y-axis,
  plus a 20-episode moving average. Early episodes hit the 1000-step cap;
  within a few dozen episodes the curve drops sharply and settles around
  roughly 150–250 steps.
- **`cost_to_go.png`** — two 3D surfaces over the (position, velocity) grid:
  the SARSA cost-to-go `-max_a q(s, a)` and the Monte Carlo estimate `-v(s)`
  under the learned greedy policy. Both show the spiral valley structure —
  states with momentum toward the goal are cheap, states stalled at the
  bottom are expensive.

Default hyperparameters (top of `train.py`): 300 episodes, 1000-step cap,
8 tilings of 8×8 bins, α = 0.1/n_tilings, γ = 1.0, ε = 0.05, MC evaluation
for 50 episodes with α = 0.05/n_tilings, seed 0.
