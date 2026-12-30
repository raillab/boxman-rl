#!/usr/bin/env bash
# Train every baseline on several tasks, compare DQN in JAX and in PyTorch, and draw the figures and tables:
#
#     bash baselines/run_all.sh                      # everything (needs an NVIDIA GPU; about three and a half hours on an RTX 2080 Ti)
#     SEEDS="0" bash baselines/run_all.sh            # one seed instead of three
#     OUT=runs/try bash baselines/run_all.sh         # somewhere other than runs/results
#
# Each seed trains on its own, so that the training times can be compared. Finished runs are skipped unless their
# settings here have changed, so run it again to carry on after a stop. Each run keeps its output in train.log. Set the
# environment up first, with `uv sync --extra cuda`.
cd "$(dirname "$0")/.." || exit 1
OUT=${OUT:-runs/results}
SEEDS=${SEEDS:-0 1 2}
failed=()

train() {  # train NAME SCRIPT OPTIONS...: each seed into $OUT/NAME/seed_N, unless that is already done
    local name="$1" script="$2" seed
    shift 2
    local command=(uv run --no-sync python -m "baselines.$script")
    [ "$script" = sb3_dqn ] && command=(uv run --script baselines/sb3_dqn.py)
    for seed in $SEEDS; do
        local out="$OUT/$name/seed_$seed"
        if [ -e "$out/done" ] && [ "$(cat "$out/done")" = "$script $*" ]; then echo "== $out: already done"; continue; fi
        rm -rf "$out" && mkdir -p "$out"
        if "${command[@]}" "$@" --seed "$seed" --no-figures --out "$out" > "$out/train.log" 2>&1; then
            echo "$script $*" > "$out/done"
            echo "== $out: $(grep 'Training took' "$out/train.log")"
        else
            echo "== $out: FAILED, see train.log there"
            failed+=("$out")
        fi
    done
}

compare() {  # compare NAME RUNS... [options]: a figure and a table of several runs, in $OUT/NAME.png and .md
    local name="$1"
    shift
    uv run --no-sync python -m baselines.results "$@" --out "$OUT/$name.png" > "$OUT/$name.md" || failed+=("$OUT/$name.png")
}

# The exploration schedules keep the share of training that they have by default (DQN half, PQN a tenth).
steps() {  # steps N: the options for training for N steps
    pqn=(--total-timesteps "$1" --total-timesteps-decay "$1" --log-every $(($1 / 60)))
    ppo=(--total-timesteps "$1" --log-every $(($1 / 60)))
    dqn=(--total-timesteps "$1" --epsilon-anneal-time $(($1 / 2)) --log-every $(($1 / 60)))
}

setting() {  # setting NAME TITLE OPTIONS...: every method on one setting
    local name="$1" title="$2"
    shift 2
    train "$name/pqn" pqn "${pqn[@]}" "$@"
    train "$name/ppo" ppo "${ppo[@]}" "$@"
    train "$name/dqn" dqn "${dqn[@]}" "$@"
    compare "$name" "$OUT/$name/dqn" "$OUT/$name/ppo" "$OUT/$name/pqn" --title "$title"
}

steps 300000
setting blue "Blue" --task blue
setting blue_not_square "Blue AND NOT square" --task "blue & ~square"
setting purple_or_circle "Purple OR circle" --task "purple | circle"
setting slip "Blue, slipping with probability 0.1" --task blue --slip-prob 0.1

# DQN in PyTorch, to compare with DQN in JAX above
train pytorch/sb3 sb3_dqn "${dqn[@]}" --task blue
compare pytorch "$OUT/blue/dqn" "$OUT/pytorch/sb3" --labels "DQN in JAX" "DQN in PyTorch (SB3)" --title "Blue"

# The objects in random places: harder, as the agent has to find them in the image
steps 2000000
setting random_layout "Blue, with the objects in random places" --task blue --fixed-objects false

if [ ${#failed[@]} -gt 0 ]; then printf 'Failed:\n'; printf '  %s\n' "${failed[@]}"; exit 1; fi
echo "All done: see $OUT"
