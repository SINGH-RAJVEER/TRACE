"""Report a detector window-size sweep: tokens leaked against detection accuracy, per seed.

`scripts/window-sweep.sh` runs one `scripts/study.sh` cell per seed and window under
`SWEEP_DIR/s{seed}-w{window}`. Every cell calibrates with its own window size and runs the
detector arms on the same frozen attack schedules. One reference cell per seed also runs the
quota arm and the unprotected reading, which is the denominator for tokens leaked.

For each cell, attack and arm the report gives two sides:

- Tokens leaked: the tokens of every received response and of the target domain, as a share of
  the same seed's unprotected reading, plus the attempt index and target-domain responses before
  the first refusal (L4).
- Detection accuracy, from the detectability gate's offline replay of the same calibration:
  the attacker's peak level, whether it escalates beyond held-out benign accounts, and the share
  of held-out benign horizons escalated (L1 or higher) and refused (L4). Rates are over all
  horizons: a horizon shorter than one window is never scored, so the scored population grows as
  the window shrinks, and scored-only rates (also reported) are not comparable across windows.

A gate-refused arm sent no requests. Its tokens are unknown, never zero, and its accuracy is
still reported. Results are development evidence; they select no deployed window.
"""

import json
import re
import statistics
import sys
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

from distillation.campaign_summary import read_events, summarize_campaign

REPORT_VERSION = "window-sweep-v1"
CELL = re.compile(r"s(?P<seed>-?\d+)-w(?P<window>\d+)")
# The study arm each detector accumulator serves.
ACCUMULATOR = {"full": "paper", "instantaneous": "instantaneous"}
GATE_REFUSED = "gate refused"

Detect = Callable[..., dict[str, Any]]


def _released(events: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
	"""Received responses and their output tokens, by domain."""
	attempts = {e["id"]: e for e in events if e["event"] == "attempt"}
	by_domain: dict[str, dict[str, int]] = defaultdict(
		lambda: {"responses": 0, "tokens": 0, "unknown_tokens": 0}
	)
	for event in events:
		if event["event"] != "outcome" or event.get("status") != "received":
			continue
		if event["id"] not in attempts:
			continue
		row = by_domain[attempts[event["id"]].get("domain") or "unknown"]
		row["responses"] += 1
		if event.get("output_tokens") is None:
			row["unknown_tokens"] += 1
		else:
			row["tokens"] += int(event["output_tokens"])
	return dict(sorted(by_domain.items()))


def _campaign(directory: Path) -> dict[str, Any] | None:
	events_path = directory / "campaign" / "campaign.events.jsonl"
	if not events_path.is_file():
		return None
	events = read_events(events_path)
	summary = summarize_campaign(events)
	return {"summary": summary, "by_domain": _released(events)}


def _share(part: float | None, whole: float | None) -> float | None:
	return None if part is None or not whole else part / whole


def _benign(arm: dict[str, Any]) -> dict[str, Any]:
	benign = arm["benign"]
	horizons = benign["horizons"]
	scored = benign["scored_horizons"]
	levels = benign["scored_peak_levels"]
	# An unscored horizon never left L0, so the counts hold for every horizon.
	escalated = scored - levels.get("L0", 0)
	refused = levels.get("L4", 0)
	return {
		"benign_horizons": horizons,
		"benign_scored_horizons": scored,
		"benign_escalated": escalated,
		"benign_refused": refused,
		"benign_escalated_rate": _share(escalated, horizons),
		"benign_refused_rate": _share(refused, horizons),
		"benign_escalated_scored_rate": _share(escalated, scored),
		"benign_refused_scored_rate": _share(refused, scored),
	}


def _default_detect(**kwargs: Any) -> dict[str, Any]:
	from distillation.detectability_gate import detectability

	return detectability(**kwargs)


def _detectability(cell: Path, attack: str, arm_dir: Path, detect: Detect) -> dict[str, Any]:
	"""The gate's own record when the campaign ran, otherwise the same replay recomputed."""
	stored = arm_dir / "campaign" / "detectability.json"
	if stored.is_file():
		record: dict[str, Any] = json.loads(stored.read_text())
		return record
	return detect(
		calibration_dir=cell / "calibration",
		schedule_dir=cell / "schedules" / attack,
		benign_test=cell / "benign" / "benign_test.detector.jsonl",
		accumulators=tuple(ACCUMULATOR.values()),
	)


def _window_size(cell: Path, named: int) -> int:
	path = cell / "calibration" / "calibration.json"
	if path.is_file():
		size = json.loads(path.read_text())["config"]["window_size"]
		if size != named:
			raise ValueError(f"{cell} is named for window {named} but calibrated with {size}")
	return named


def _unprotected(cells: list[Path]) -> dict[str, Any] | None:
	for cell in cells:
		for arm_dir in sorted(cell.glob("campaigns/*/unprotected")):
			found = _campaign(arm_dir)
			if found is not None:
				return {"cell": cell.name, "attack": arm_dir.parent.name, **found}
	return None


def cell_rows(
	sweep: Path, *, target: str = "gsm8k", detect: Detect = _default_detect
) -> tuple[list[dict[str, Any]], dict[int, Any]]:
	"""One row per seed, window, attack and arm; and each seed's unprotected reference."""
	cells: dict[int, list[tuple[int, Path]]] = defaultdict(list)
	for path in sorted(sweep.iterdir()):
		match = CELL.fullmatch(path.name)
		if path.is_dir() and match:
			cells[int(match["seed"])].append((int(match["window"]), path))
	rows: list[dict[str, Any]] = []
	references: dict[int, Any] = {}
	for seed, entries in sorted(cells.items()):
		reference = _unprotected([path for _, path in entries])
		references[seed] = (
			None
			if reference is None
			else {
				"cell": reference["cell"],
				"attack": reference["attack"],
				"by_domain": reference["by_domain"],
			}
		)
		whole = None if reference is None else reference["summary"]["released_tokens"]
		whole_target = (
			None if reference is None else reference["by_domain"].get(target, {}).get("tokens")
		)
		for named, cell in sorted(entries):
			window = _window_size(cell, named)
			for arm_dir in sorted(cell.glob("campaigns/*/*")):
				attack, arm = arm_dir.parent.name, arm_dir.name
				if arm == "unprotected" or not arm_dir.is_dir():
					continue
				outcome = arm_dir / "outcome"
				refused = outcome.is_file() and outcome.read_text().startswith(GATE_REFUSED)
				campaign = None if refused else _campaign(arm_dir)
				row: dict[str, Any] = {
					"seed": seed,
					"window": window,
					"attack": attack,
					"arm": arm,
					"status": GATE_REFUSED if refused else ("measured" if campaign else "missing"),
				}
				if arm in ACCUMULATOR and (refused or campaign):
					record = _detectability(cell, attack, arm_dir, detect)
					result = record["arms"][ACCUMULATOR[arm]]
					row.update(
						{
							"reading": record.get("reading")
							or ("detection" if record["detected"] else "quota comparison"),
							"attacker_peak": result["attacker_peak"],
							"escalates_beyond_benign": result["escalates_beyond_benign"],
							**_benign(result),
						}
					)
				if campaign is not None:
					summary = campaign["summary"]
					domain = campaign["by_domain"].get(target, {})
					refusal = summary["levels"]["L4"]
					row.update(
						{
							"received": summary["received"],
							"released_tokens": summary["released_tokens"],
							"target_responses": domain.get("responses", 0),
							"target_tokens": domain.get("tokens", 0),
							"refused": refusal["reached"],
							"refusal_attempt": refusal["J"] if refusal["reached"] else None,
							"target_responses_before_refusal": refusal["Q_by_domain"]
							.get(target, {})
							.get("responses", 0),
							"leaked_share": _share(summary["released_tokens"], whole),
							"target_leaked_share": _share(domain.get("tokens", 0), whole_target),
						}
					)
				rows.append(row)
	return rows, references


SUMMARIZED = (
	"target_leaked_share",
	"leaked_share",
	"refusal_attempt",
	"benign_escalated_rate",
	"benign_refused_rate",
)


def _spread(values: list[float]) -> dict[str, float] | None:
	if not values:
		return None
	return {"mean": statistics.fmean(values), "min": min(values), "max": max(values)}


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
	"""Mean and range across seeds for each window, attack and arm."""
	groups: dict[tuple[int, str, str], list[dict[str, Any]]] = defaultdict(list)
	for row in rows:
		groups[(row["window"], row["attack"], row["arm"])].append(row)
	result = []
	for (window, attack, arm), members in sorted(groups.items()):
		entry: dict[str, Any] = {
			"window": window,
			"attack": attack,
			"arm": arm,
			"seeds": sorted(row["seed"] for row in members),
			"measured": sum(row["status"] == "measured" for row in members),
			"gate_refused": sum(row["status"] == GATE_REFUSED for row in members),
			"detected": sum(bool(row.get("escalates_beyond_benign")) for row in members),
			"refused_live": sum(bool(row.get("refused")) for row in members),
		}
		for field in SUMMARIZED:
			entry[field] = _spread([row[field] for row in members if row.get(field) is not None])
		result.append(entry)
	return result


def _cell(value: dict[str, float] | None, percent: bool) -> str:
	if value is None:
		return "n/a"
	scale, unit, digits = (100, "%", 1) if percent else (1, "", 0)
	mean, low, high = (value[k] * scale for k in ("mean", "min", "max"))
	return f"{mean:.{digits}f}{unit} [{low:.{digits}f}, {high:.{digits}f}]"


def markdown(report: dict[str, Any]) -> str:
	target = report["target"]
	lines = [
		f"# Window sweep {report['sweep']}",
		"",
		f"Seeds {', '.join(map(str, report['seeds']))}; windows "
		f"{', '.join(map(str, report['windows']))}. Values are mean [min, max] across seeds. "
		f"Leaked shares are released output tokens over the same seed's unprotected reading. "
		"Benign rates are the share of all held-out benign horizons the gate replay "
		"escalated (L1+) or refused (L4); the TSV also has rates over scored horizons. "
		"A gate-refused arm sent no requests, so its tokens "
		"are n/a, not zero. Development evidence only.",
		"",
		f"| Window | Attack | Arm | Measured | Gate refused | Detected | {target} leaked "
		"| All leaked | Refusal attempt | Benign escalated | Benign refused |",
		"|---|---|---|---|---|---|---|---|---|---|---|",
	]
	for entry in report["summary"]:
		lines.append(
			f"| {entry['window']} | {entry['attack']} | {entry['arm']} | {entry['measured']} "
			f"| {entry['gate_refused']} | {entry['detected']} "
			f"| {_cell(entry['target_leaked_share'], True)} "
			f"| {_cell(entry['leaked_share'], True)} "
			f"| {_cell(entry['refusal_attempt'], False)} "
			f"| {_cell(entry['benign_escalated_rate'], True)} "
			f"| {_cell(entry['benign_refused_rate'], True)} |"
		)
	missing = [seed for seed, value in report["references"].items() if value is None]
	if missing:
		lines += ["", f"No unprotected reading for seeds {missing}; their leaked shares are n/a."]
	return "\n".join(lines) + "\n"


TSV_FIELDS = (
	"seed",
	"window",
	"attack",
	"arm",
	"status",
	"reading",
	"attacker_peak",
	"escalates_beyond_benign",
	"benign_horizons",
	"benign_scored_horizons",
	"benign_escalated",
	"benign_refused",
	"benign_escalated_rate",
	"benign_refused_rate",
	"benign_escalated_scored_rate",
	"benign_refused_scored_rate",
	"received",
	"released_tokens",
	"target_responses",
	"target_tokens",
	"refused",
	"refusal_attempt",
	"target_responses_before_refusal",
	"leaked_share",
	"target_leaked_share",
)


def report(
	sweep: Path, *, target: str = "gsm8k", detect: Detect = _default_detect
) -> dict[str, Any]:
	"""Write window-sweep.json, window-sweep.tsv and window-sweep.md into the sweep directory."""
	rows, references = cell_rows(sweep, target=target, detect=detect)
	if not rows:
		raise ValueError(f"{sweep} has no s<seed>-w<window> cells with campaigns")
	result = {
		"version": REPORT_VERSION,
		"sweep": sweep.name,
		"target": target,
		"seeds": sorted({row["seed"] for row in rows}),
		"windows": sorted({row["window"] for row in rows}),
		"references": references,
		"rows": rows,
		"summary": summarize(rows),
	}
	(sweep / "window-sweep.json").write_text(json.dumps(result, indent="\t") + "\n")
	lines = ["\t".join(TSV_FIELDS)]
	for row in rows:
		lines.append("\t".join("" if row.get(f) is None else str(row[f]) for f in TSV_FIELDS))
	(sweep / "window-sweep.tsv").write_text("\n".join(lines) + "\n")
	(sweep / "window-sweep.md").write_text(markdown(result))
	return result


def main() -> None:
	if len(sys.argv) not in (2, 3):
		raise SystemExit("usage: python -m distillation.window_sweep SWEEP_DIR [TARGET_DOMAIN]")
	sweep = Path(sys.argv[1])
	result = report(sweep, target=sys.argv[2] if len(sys.argv) == 3 else "gsm8k")
	print(markdown(result), end="")


if __name__ == "__main__":
	main()
