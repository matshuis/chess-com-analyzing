# chess-com-analyzing

Analyze chess.com games — initial scaffold.

The chess.com analyzer runs on the Python standard library and a vanilla
HTML/CSS/JS frontend. The optional AlphaZero-style training engine uses
PyTorch, NumPy, and python-chess (see `pyproject.toml` and `uv.lock`).

## Files

- `download_games.py` — *optional offline cache.* Fetches every public
  game for a chess.com username via the public API and writes
  `games.json`. The UI loads it automatically if it's present.
- `server.py` — tiny static file server (uses `http.server`) so the
  browser can load the assets locally.
- `index.html`, `style.css`, `app.js` — the web UI:
  - **Review games:** load a chess.com username, filter games, and replay
    moves with the board controls, move list, or keyboard.
  - **Play:** use the board for free play or start a game against the
    champion; this mode hides the game browser and replay controls.
  - Switching back to review restores the previously selected game.
- `pieces.svg` — original vector chess pieces for the green-and-cream
  board; no external artwork or network-loaded assets are required.

## Usage

```bash
# 1. start the static server
uv run server.py

# 2. open http://localhost:8000 and type a chess.com username
#    (or open http://localhost:8000/?user=<name> to auto-load)
```

### Install on Android

The analyzer is an installable Progressive Web App (PWA). Deploy it over
HTTPS, open it in Chrome on Android, then use Chrome's **Install app** or
**Add to Home screen** option. For local testing, `localhost` is also a
secure context; a phone accessing the development server by computer IP
needs HTTPS for service-worker installation.

The app shell is cached for offline startup. Loading games from chess.com
and playing against the Python champion still require their respective
network services.

### Game summaries

Selecting a game first shows per-player estimated accuracy and counts for
blunders, mistakes, good, and brilliant moves. Stockfish 19 Lite analyzes
the game in the browser at 100 ms per position; the engine files are about
1.8 MB and are cached with the PWA shell. Accuracy is an engine estimate,
not Chess.com's score. Move labels use centipawn-loss thresholds: blunder
at 300 cp, mistake at 100 cp, inaccuracy above 50 cp, and good at 50 cp or
less. Brilliant means the engine's best move that also sacrifices at least
two pawns while keeping centipawn loss to 20 or less.

The summary also plots White's evaluation through the game, highlights
large evaluation losses, and lists defining moments. Select chart points or
moment entries to jump to a position; previous/next controls navigate the
moments during move review. Move classifications appear in the move list,
and the selected move shows Stockfish's preferred move, evaluation change,
and a short principal variation in coordinate notation. Forced-mate
evaluations are called out where available. These are quick engine estimates,
not natural-language explanations or Chess.com's official analysis.

The bundled Stockfish.js 19 Lite single-threaded engine is GPL-3.0, like
this repository. Its upstream source is
[nmrugg/stockfish.js](https://github.com/nmrugg/stockfish.js).

The web UI fetches archives directly from chess.com's public API
(`https://api.chess.com/pub/player/<user>/games/archives`). Games
appear in the list incrementally as each monthly archive arrives.

### Optional offline cache

If you'd rather download games once and replay them offline, run:

```bash
uv run download_games.py <username>   # writes games.json
uv run server.py
```

If `games.json` exists in the project root, the UI silently loads it
on startup so you don't need a network connection.

Pass `--full` to `download_games.py` to keep every API field instead
of the slimmed copy.

## Notes / next steps

- The PGN replay engine in `app.js` implements just enough chess
  (SAN, captures, castling, en passant, promotion, pin-aware
  disambiguation) to step through real games. It is not a full move
  generator and will not validate user-entered moves.
- `games.json` is a slimmed copy of the chess.com response by default;
  pass `--full` to `download_games.py` to keep every field.

## AlphaZero-style training engine

The separate Python engine in `az_*.py` is a compact, complete self-play
policy/value training loop; it does not replace the analyzer's existing
`chess_engine.py`. It uses `python-chess` for legal move generation, a
PyTorch residual network, PUCT MCTS, self-play targets, a bounded replay
buffer, and candidate-vs-champion evaluation.

### Setup and first run

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and use
Python 3.10+ (Python 3.12 is used in Docker). Dependencies are declared in
`pyproject.toml` and resolved in the committed `uv.lock`. On Linux and Windows,
uv installs PyTorch 2.7.1 from the CUDA 12.8 wheel index; macOS uses PyPI.
CUDA wheels also run on CPU, but GPU use requires a compatible NVIDIA driver.

```bash
uv sync --locked
uv run train.py --device auto --iterations 1 \
  --games-per-iteration 2 --simulations 16 --eval-games 2 \
  --eval-simulations 8 --train-steps 10 --batch-size 64
```

`uv sync --locked` creates or updates `.venv` and includes pytest from the
development dependency group. No manual activation or pip commands are
needed. Run Python tests with `uv run pytest -q` and GUI tests with
`node --test tests/test_gui_castling.js`. Use `uv add PACKAGE` to change
dependencies, or `uv add --dev PACKAGE` for development tools; commit both
`pyproject.toml` and the resulting `uv.lock`. Use `uv lock --upgrade` for an
intentional dependency refresh. Training and GUI commands use `uv run`;
VS Code's Python debugger can continue using the `.venv` interpreter.

### Optional MLflow tracking

Install the optional tracking dependency group and enable tracking for a run:

```bash
uv sync --locked --group tracking
uv run --group tracking train.py --mlflow --iterations 5 \
  --baseline-checkpoint runs/baseline/champion.pt --baseline-eval-games 20
```

By default, MLflow uses a local SQLite database at `./mlflow.db` and the
`chess-com-analyzing` experiment. Set `--mlflow-tracking-uri` to use another
MLflow tracking server or store, and `--mlflow-experiment` to select another
experiment. Each training invocation creates a run; iteration number is the
metric step. Hyperparameters, losses, evaluation/promotion results, tactical
checks, and optional fixed-baseline results are logged. The iteration
`scorecard.json` is uploaded as an artifact. The frozen baseline is stored once
under `baseline/`, and existing champion, learner, and replay files are archived
under `initial_state/` at startup. Each completed iteration uploads `champion.pt`,
`latest.pt` (including optimizer and scaler state), and `replay.npz` under
`iterations/iteration-NNNNNN/checkpoints/`, including rejected learners.
Local files remain the source for training resume and GUI play; PGNs stay local.
To restore an archived iteration, download all three files from the same
`checkpoints/` directory into your training output directory before resuming.
Allow roughly 190 MB of artifact storage per iteration with the default network.
Artifact uploads happen after local iteration state is saved; upload errors stop
the run explicitly rather than silently discarding tracking data.

Open the local tracking UI with:

```bash
uv run --group tracking mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Alternatively, after installing the tracking dependency group, select
**MLflow UI (http://127.0.0.1:5000)** in VS Code's **Run and Debug** panel
and press **F5**. Use the workspace `.venv` interpreter, then open
http://127.0.0.1:5000 in your browser.

`--device auto` selects CUDA when the installed PyTorch build can use it and
otherwise runs on CPU. The first run writes `runs/az/champion.pt`,
`runs/az/latest.pt`, and `runs/az/replay.npz`; subsequent runs resume from
those files. `latest.pt` holds the continuously trained **learner**, including
AdamW optimizer moments, update counters, and mixed-precision scaler state.
`champion.pt` holds the GUI opponent and changes weights only on promotion.
Rejected candidates now keep their learner updates for the next iteration;
self-play uses the learner, and evaluation compares it against the champion.
The learner can become worse as well as better: continued training is not a
guarantee of improvement.

Existing checkpoints migrate automatically: if `latest.pt` has no learner
state, training initializes the learner from `champion.pt` with a fresh
optimizer (old optimizer state was never saved). Keep all three files together
when resuming or backing up. The iteration number on the champion records
the last completed iteration, not necessarily the last promotion.
Replay saves use a temporary file and atomic replacement, so an interrupted
write does not overwrite the previous complete replay archive. Checkpoints
and replay are still saved separately, not as one atomic iteration snapshot.
If an older run has an unreadable replay archive, preserve it and restore a
validated MLflow backup. Restore all three files from the same iteration for
an exact saved state. Alternatively, deliberately restoring only an older
replay retains newer model/optimizer progress but loses newer replay examples;
this is not an exact resume. Training does not silently skip corrupt replay.
Changing `--learning-rate` on resume updates the rate while keeping optimizer
moments. Switching CPU/CUDA retains optimizer state; the scaler is restored
on CUDA when available, preserved while training on CPU, and initialized
when resuming a CPU-only checkpoint.
Training is intentionally opt-in and does not download data.

Self-play samples moves from MCTS visit counts at temperature 1 for the first
60 plies (30 full moves), then chooses the most-visited move. Configure this
window with `--temperature-moves 60`; use `--temperature-moves 30` for the
previous behavior or `--temperature-moves 0` to disable move sampling.
The setting must be non-negative and affects only self-play: evaluation
remains deterministic without exploration noise. Self-play still adds root
exploration noise on every searched move, including after the sampling window.

### Inspecting training games

Training automatically saves every self-play and evaluation game as a PGN
(chess replay text, not a PNG image). No extra flag or dependency is needed.
Files are stored under the output directory, for example:

```text
runs/az/games/iteration-000033/selfplay-001.pgn
runs/az/games/iteration-000033/evaluation-001.pgn
```

Import a file into a PGN-compatible chess analysis board to step through the
full game, or open it as text. Records include opening moves, player roles,
result, termination reason, final FEN, iteration, and search budget.
Comments identify repeated positions and their earlier ply numbers
(ply 0 is the initial position). When a draw is claimable by announcing a
move that would complete threefold repetition, the final comment lists those
moves explicitly; they are not added to the played move sequence.
Move-cap draws are marked as adjudications, not natural chess terminations.

Records work with both sequential and parallel workers; only the trainer
writes files, in game-number order. Each record is saved as soon as the trainer
receives that game's result, independently of iteration-end checkpoints.
Resuming normally creates the next iteration's directory; rerunning an
interrupted iteration replaces matching game-number files. Earlier iterations
are retained, so game records accumulate over time. Existing checkpoints and
replay data cannot reconstruct previously played games.

### Optional draw claims and independent scorecards

Threefold repetition and the fifty-move rule are now optional claims in search,
self-play, evaluation, and champion gameplay. Search considers claiming as a
zero-value action alongside legal moves; the game stops only if that action is
selected. Automatic fivefold repetition, the seventy-five-move rule, checkmate,
stalemate, and insufficient material remain mandatory endings. Search checks
for immediate checkmates before consulting network priors, so a claim cannot
hide a mate in one. In the GUI, **Claim draw** appears when the human can claim;
the human can instead continue playing. PGNs mark actual claims with
`DrawClaimed "true"` and never insert a null move into the played history.

Existing weights, optimizer state, replay files, and training hyperparameters
are unchanged. The internal claim action has no learned policy output, keeping
the 4,672-action checkpoint format compatible: its search prior is uniform
relative to the legal move count, with ordinary move priors scaled accordingly.
At claimable leaf positions the value cannot be worse than a draw. Claim-only
decisions add no artificial move-policy example; other policy targets are
normalized over ordinary moves. Older replay data retains its original labels,
including draws caused by the previous automatic-claim behavior. New examples
gradually replace it; pre-fix and post-fix evaluation scores are not directly
comparable.

Each iteration saves `scorecard.json` beside its PGNs. It records the promotion
match score and a versioned 11-position tactical suite: the three recorded
claimable mate positions, five hanging-queen captures (rook, knight, bishop,
and pawn), a capture-promotion, and two defensive positions from iteration 67.
Defensive checks accept every legal move that avoids allowing mate in one;
they do not claim to identify the best strategic move. Each case
includes the selected search move, expected moves, and the network's independent
top legal policy move and probability mass on the expected moves. It also
records root-child priors, visits, and mean values from the searching player's
perspective (`null` for unvisited children). Forced mate-in-one decisions are
marked `mate_safeguard` and have no search-tree statistics. Mate checks
exercise the deterministic mate-in-one safeguard, not learned strength; use
policy scores and capture checks as additional signals. This tiny suite is a
regression scorecard, not a comprehensive chess-strength rating. Suite version 2
preserves the original five positions first, adds six cases, and removes an
illegal alternative move from the first mate case. Compare individual cases,
not aggregate pass counts, with older scorecards.

For a fixed reference opponent, supply a separate backed-up checkpoint:

```bash
uv run train.py --device auto --workers 8 --iterations 5 \
  --games-per-iteration 32 --simulations 128 --temperature-moves 60 \
  --eval-games 20 --eval-simulations 128 --train-steps 100 --batch-size 128 \
  --baseline-checkpoint runs/baseline/champion.pt --baseline-eval-games 20
```

Replace the baseline path with your copy. Baseline evaluation is opt-in
(`--baseline-eval-games 0` by default), uses the existing evaluation search
budget and openings, and runs through the same worker pool. It adds games, not
optimizer updates, and never affects promotion. Baseline weights remain fixed
in memory across iterations; their SHA-256 is logged, included in baseline
PGNs and the JSON scorecard, and checked for file changes each iteration.
The active learner/champion paths cannot be used as the baseline. Baseline
models can have different network dimensions. Results are saved as
`baseline-001.pgn`, etc.; counts above twice the selected opening-suite size
repeat positions rather than adding independent starts.
Keep this file unchanged across experiments. Docker includes the new rule and
scorecard modules; rebuild the image after these changes.

### Faster self-play and evaluation

Use `--workers 8` to run games on eight CPU processes while the trainer batches
their inference requests on one GPU. Start with four workers if RAM is limited;
each worker imports PyTorch but does not load network weights or create a CUDA
context. Workers stay alive across iterations, and optimizer training still
runs on the trainer's GPU. For example:

```bash
uv run train.py --device auto --iterations 5 \
  --workers 8 --games-per-iteration 32 --simulations 64 \
  --temperature-moves 60 --eval-games 20 --eval-simulations 128 \
  --train-steps 100 --batch-size 128
```

The default `--workers 1` retains sequential execution. Parallel mode keeps
simulation budgets, draw rules, sampling windows, and paired evaluation
openings unchanged. Evaluation pairs run on separate workers; results are
reported in their original order. Self-play uses independent per-game random
seeds, so it does not reproduce the sequential mode's exact games. Batched
GPU arithmetic can also introduce small numerical differences in move choices.
Worker failures abort training explicitly, and workers are stopped on exit.
The pool also works on CPU, although speedup depends on the hardware and
workload. More workers are not always faster: benchmark four and eight, and
watch RAM usage. Startup and short games can outweigh the batching benefit.
Increasing `--batch-size` separately may improve optimizer throughput if GPU
memory permits, but changes the training experiment; it is not required for
parallel game generation.

### Training in Docker

The training-only image includes PyTorch 2.7.1 with CUDA 12.8, plus the
dependencies locked in `uv.lock`, installed with `uv sync --locked --no-dev`.
It excludes the GUI, local virtual
environment, game data, and checkpoints. The CUDA image also runs on CPU.
The base image targets Linux x86-64; for the RTX 5050/5060, use a host
NVIDIA driver compatible with CUDA 12.8.

Build once from the project root:

```bash
docker build -t chess-training .
mkdir -p runs
```

GPU training requires the NVIDIA Container Toolkit configured for Docker
(or GPU-enabled Docker Desktop with WSL2 on Windows). The NVIDIA driver
belongs on the host; you do not need a separate host Python environment.
Follow the [NVIDIA Container Toolkit installation guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
If Docker reports `no known GPU vendor found` or cannot select a device
driver with GPU capabilities, configure the host's container toolkit first;
reinstalling PyTorch inside the image will not fix GPU passthrough.
Run one short training iteration:

```bash
docker run --rm --init --gpus all \
  --user "$(id -u):$(id -g)" \
  --mount type=bind,source="$(pwd)/runs",target=/app/runs \
  chess-training \
  --device cuda --iterations 1 \
  --games-per-iteration 2 --simulations 16 --eval-games 2 \
  --eval-simulations 8 --train-steps 10 --batch-size 64
```

The container entrypoint is `uv run --frozen --no-sync train.py`, using the
environment installed during the image build without downloads at runtime.
All arguments after `chess-training` are forwarded directly to `train.py`.
For CPU-only execution, omit `--gpus all` and use `--device cpu`. The
commands above use Bash/Linux or WSL; the `--user` option keeps generated
files owned by your host user. The image defaults to UID/GID 1000 otherwise.

The bind mount is essential: the default output path `/app/runs/az` maps to
your host's `runs/az`. Repeating the command resumes the learner, champion, and
replay buffer; the GUI can load the same host `runs/az/champion.pt`. Do not
run multiple trainers against the same output directory. For an independent
experiment, append `--output-dir runs/experiment-name`. Changing network
dimensions also requires a separate output directory.

Useful checks:

```bash
docker run --rm chess-training --help
docker run --rm --gpus all --entrypoint uv chess-training \
  run --frozen --no-sync python -c "import torch; print(torch.__version__, torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

Using `--device cuda` deliberately fails if GPU access is unavailable rather
than quietly training on CPU. Checkpoints are saved at iteration boundaries;
interrupting midway through an iteration loses its unsaved progress.
Rebuild the image after changing training code or dependencies. The image is
large because it includes the CUDA runtime. Pass `--workers 8` to enable
parallel games and batched inference inside the container as well.

### Play against your champion

Start the existing GUI server; no champion-specific arguments are required:

```bash
uv run server.py
```

Open http://localhost:8000, set the **Checkpoint** project-relative path
(default `runs/az/champion.pt`), **Device** (Auto, CPU, or CUDA GPU), and
**Simulations** (1-1024, default 512). Select White or Black next to **Play as**, and
click **Play champion** to load the model. Click a piece and its destination on the existing
board. The champion replies automatically; when playing Black, it makes
the opening move. Human pawn promotions currently auto-promote to queens.
To castle, click your king and then g1/c1 (White) or g8/c8 (Black).
The destination is offered only when castling is legal; the rook moves
automatically.

Use **Hints: on/off** below the board to toggle tactical arrows, hanging-piece
warnings, opening advice, and move annotations/evaluations. Hints start enabled
and the setting stays in effect across games until the page is reloaded.
Legal-move indicators remain available when hints are off.

The server validates the complete UCI history with python-chess, preserving
the network's position history and draw rules. The status label reports
thinking, errors, and game results. **Retry reply** retries a failed request.
You can review earlier moves, but must return to the latest move to play.
**Reset** returns to two-player free play; selecting an archived game exits
champion mode. Starting **Play champion** again begins a fresh game.

The checkpoint supplies its own network dimensions, so no `--channels` or
`--blocks` flags are needed. The default is 512 simulations per move; use
16-128 for faster replies with less search. Settings are captured when starting a game; click
**Play champion** again to apply changes. Updated checkpoint files reload
automatically on the next request. Paths must point to `.pt` files inside
the project. Dependencies load lazily, so the analyzer alone still runs
with only the standard library at runtime (uv installs the full project
environment). The existing `--champion`, `--device`, and
`--simulations` server flags remain available for command-line use.

### Model and action representation
- **Input:** 102 x 8 x 8 planes: eight historical positions with six
  current-player and six opponent piece planes each, four relative
  castling-right planes, an en-passant plane, and a normalized halfmove-clock
  plane. Black-to-move positions are rank-flipped so the side to move always
  advances toward rank eight; missing history at game start repeats the
  earliest available position.
- **Network:** 3x3 convolutional stem, six residual blocks of 96 channels by
  default, then separate policy and value heads. The policy predicts 73 planes
  per square (56 sliding moves, 8 knight moves, 9 underpromotions), or 4,672
  action logits. The value head predicts the game result from -1 to +1 for the
  player to move.
- **Search:** PUCT MCTS with 48 simulations per move by default, legal-move
  masking, and Dirichlet root noise during self-play. Search visit counts are
  the policy targets; terminal game results are the value targets.
- **Training:** AdamW minimizes policy cross-entropy plus value MSE from
  uniformly sampled positions in the bounded replay buffer. A candidate is
  retained as champion when it scores at least 55% in a small, alternating-
  color match against the previous champion. The default four-game match is
  only a quick filter; use 20-40 evaluation games before treating promotion
  scores as meaningful.

Evaluation uses ten fixed four-ply opening sequences (Open Game, Sicilian,
French, Caro-Kann, Queen's Gambit, Slav, two Indian setups, English, and
Reti), rather than repeatedly starting at the initial board. Each opening
is played twice with candidate colors swapped and identical search budgets.
`--eval-games` must be even: 20 games cover all ten openings, four games
cover the first two, and counts above 20 cycle through the same opening
suite (so they do not add new independent starting positions).
This default is named `--evaluation-suite legacy-v1` and remains unchanged.
For broader evaluation, use `--evaluation-suite expanded-v2 --eval-games 40`
and, when using a frozen baseline, `--baseline-eval-games 40`. The expanded
suite interleaves the ten original openings with ten distinct six-ply lines,
including Ruy Lopez, Italian, Petroff, and additional Sicilian, Caro-Kann,
Queen's Gambit, Indian, English, and Reti positions. Twenty games cover its
first ten openings; forty cover all twenty with colors swapped. Both champion
and baseline matches use the selected suite in sequential and parallel modes.
The suite name is stored in PGNs, scorecards, and MLflow parameters.
Changing suites starts a new evaluation series: do not compare aggregate
scores directly with the legacy suite. Self-play and promotion thresholds
are unchanged. Use a separate MLflow experiment for expanded-suite runs.
The order is fixed across iterations for reproducible comparisons; search
remains noise-free. Opening moves are preserved in board history for the
network and repetition detection. `--max-plies` allows that many searched
half-moves after the opening; logged `plies` includes the opening.
Self-play still starts at the initial position and is unaffected.

### Code map and data

- `az_chess.py` — canonical board features and reversible 73-plane actions.
- `az_network.py` — residual policy/value network.
- `az_mcts.py` — PUCT search and visit-target generation.
- `az_selfplay.py` — game generation and candidate/champion matches.
- `az_replay.py` — bounded replay memory and compressed sparse-policy files.
- `az_training.py` — policy/value optimization.
- `train.py` — iteration loop, checkpoints, and command-line settings.

The training dataset is generated by self-play, not downloaded. Replay data
stores compact board tensors, sparse legal-action visit distributions, and
side-to-move outcomes. It is capped at 50,000 positions by default; change
that with `--buffer-size`. No PGN corpus is required. A PGN warm-start or
larger-scale batched inference server would be a later extension, not a
hidden prerequisite.

### Laptop settings

For an 8 GB VRAM / 32 GB RAM laptop, start with the defaults (6 blocks x 96
channels, batch 128, replay 50k, 48 search simulations). The network and
training batches fit comfortably in 8 GB; self-play MCTS throughput, which
currently evaluates one leaf at a time, is the likely bottleneck. If GPU
memory or thermals are tight, lower `--batch-size` to 64 and `--channels` to
64; if games take too long, lower `--simulations` to 16-32 before shrinking
the network. Increase games per iteration and evaluation games only after
measuring end-to-end games/hour. The short smoke-test command above checks
the full pipeline but is not a meaningful strength run.

Useful monitoring includes positions/second, completed games/hour, policy and
value loss, replay size, promotion score, GPU memory, and temperature.
Training logs report self-play results and ending reasons, followed by a
white-wins/black-wins/draws summary. Evaluation logs report each game's
candidate-relative outcome and color, plies, result, and ending reason,
then total wins/draws/losses, move-cap games, score, and promotion threshold.
Evaluation game logs also include the UCI opening sequence, letting you
verify adjacent games share an opening with opposite candidate colors.
`reason=move_cap` identifies an unfinished game scored as a draw; move-cap
games are included in draw totals. A natural ending on the final allowed
ply (such as checkmate) is not counted as a move-cap draw. The logging does
not change targets or promotion rules.
Checkpoint/replay files can grow over time, so preserve `champion.pt`,
`latest.pt`, and `replay.npz` together when backing up a run.
