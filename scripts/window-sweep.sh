#!/usr/bin/env bash
# Detector window-size sweep: one scripts/study.sh cell per seed and window, then a report of
# tokens leaked against detection accuracy. Each cell lives in SWEEP_ROOT/SWEEP_ID/s{seed}-w{window}
# and resumes like any study run, so rerunning with the same SWEEP_ID continues where it stopped.
#
# Usage: scripts/window-sweep.sh [SWEEP_ID]    (or `just window-sweep [SWEEP_ID]`)
set -uo pipefail

if [ "${1:-}" = --help ]; then
	cat <<'HELP'
Usage: just window-sweep [SWEEP_ID]
Run the A2 and A5 campaigns for several seeds and detector window sizes, then write
window-sweep.md, .tsv and .json comparing tokens leaked with detection accuracy.

Settings (environment):
  SEEDS="42 43 44"                 one study cell per seed and window
  WINDOWS="10 15 20 25 30 50 75 100" detector window sizes; divisors of the 1500-request blocks
  ATTACKS="A2 A5"                  frozen attack schedules run in every cell
  REFERENCE_WINDOW=100             this cell per seed also runs the quota arm and the
                                   unprotected reading that leaked shares are measured against
  ALLOW_UNDETECTED=0               1 runs gate-refused detector arms anyway (quota comparison)
  STUDENT_TRAIN=0 UTILITY=0        the reference cell's student and every cell's utility run
  SWEEP_ROOT=artifacts/sweeps      where cells are written; nothing is exported to readings/
Other study settings (BUDGET, TEACHER_*, CONCURRENCY, ...) pass through to scripts/study.sh.
Start the teacher first (just teacher-vllm, just teacher) so cells reuse it instead of
restarting vLLM for each one.
HELP
	exit 0
fi
if [ "$#" -gt 1 ]; then
	echo "Usage: just window-sweep [SWEEP_ID]" >&2
	exit 2
fi

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT" || exit 1

SWEEP_ID=${1:-${SWEEP_ID:-window-$(date -u +%Y%m%dT%H%M%SZ)}}
SWEEP=${SWEEP_ROOT:-artifacts/sweeps}/$SWEEP_ID
SEEDS=${SEEDS:-42 43 44}
WINDOWS=${WINDOWS:-10 15 20 25 30 50 75 100}
ATTACKS=${ATTACKS:-A2 A5}
REFERENCE_WINDOW=${REFERENCE_WINDOW:-100}
DETECTOR_ARMS=${DETECTOR_ARMS:-full instantaneous}
read -ra attacks <<< "$ATTACKS"

for value in $SEEDS $WINDOWS $REFERENCE_WINDOW; do
	[[ $value =~ ^[0-9]+$ ]] || { echo "seeds and windows must be integers, got $value" >&2; exit 2; }
done
for window in $WINDOWS $REFERENCE_WINDOW; do
	[ "$window" -ge 2 ] || { echo "window $window is below the calibration minimum of 2" >&2; exit 2; }
done
[ "${#attacks[@]}" -gt 0 ] || { echo "ATTACKS is empty" >&2; exit 2; }
# The reference window always runs, and first, so each seed has its unprotected denominator and
# baseline before the smaller windows; the rest run in descending order.
windows="$REFERENCE_WINDOW $(printf '%s\n' $WINDOWS | sort -n -r -u | grep -vx "$REFERENCE_WINDOW" | tr '\n' ' ')"

mkdir -p "$SWEEP"
exec 8>"$SWEEP/.lock"
flock -n 8 || { echo "another sweep is already running in $SWEEP" >&2; exit 1; }
exec > >(tee -a "$SWEEP/sweep.log") 2>&1
note() { echo "[$(date -u +'%F %T') UTC] $*"; }
cat > "$SWEEP/sweep.env" <<EOF
SEEDS=$SEEDS
WINDOWS=$windows
ATTACKS=$ATTACKS
REFERENCE_WINDOW=$REFERENCE_WINDOW
DETECTOR_ARMS=$DETECTOR_ARMS
ALLOW_UNDETECTED=${ALLOW_UNDETECTED:-0}
STUDENT_TRAIN=${STUDENT_TRAIN:-0}
UTILITY=${UTILITY:-0}
EOF
note "sweep $SWEEP_ID: seeds [$SEEDS], windows [$windows], attacks [$ATTACKS]"

for seed in $SEEDS; do
	for window in $windows; do
		cell=s$seed-w$window
		if [ "$window" = "$REFERENCE_WINDOW" ]; then
			arms="$DETECTOR_ARMS quota" unprotected=1
		else
			arms=$DETECTOR_ARMS unprotected=0
		fi
		if [ -f "$SWEEP/$cell/exit" ] && [ "$(cut -d' ' -f1 "$SWEEP/$cell/exit")" = 0 ]; then
			note "skip $cell (complete)"
			continue
		fi
		note "cell $cell: arms [$arms], unprotected $unprotected"
		RUN_ROOT=$SWEEP SEED=$seed WINDOW_SIZE=$window ATTACKS=$ATTACKS ARMS=$arms \
			UNPROTECTED=$unprotected UNPROTECTED_ATTACK=${attacks[0]} \
			STUDENT_TRAIN=${STUDENT_TRAIN:-0} UTILITY=${UTILITY:-0} \
			ALLOW_UNDETECTED=${ALLOW_UNDETECTED:-0} EXPORT=0 \
			bash scripts/study.sh "$cell"
		code=$?
		if [ "$code" -ne 0 ]; then
			note "cell $cell failed (exit $code); see $SWEEP/$cell/run.log. Rerun with SWEEP_ID=$SWEEP_ID to resume."
			exit "$code"
		fi
		note "cell $cell done"
	done
done

note "writing the report"
uv run --frozen --extra embed python -m distillation.window_sweep "$SWEEP" \
	|| { note "report failed"; exit 1; }
note "report: $SWEEP/window-sweep.md"
