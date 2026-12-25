"""The window-sweep report over synthetic study cells, without a teacher, encoder or harness."""

import json
from pathlib import Path
from typing import Any

import pytest
from distillation.window_sweep import report


def _events(served: list[tuple[str, int, int]]) -> list[dict[str, Any]]:
	"""(domain, output tokens, level) per query; level 4 is a refusal."""
	events: list[dict[str, Any]] = []
	for index, (domain, tokens, level) in enumerate(served, start=1):
		prompt = f"p{index}"
		events.append(
			{
				"event": "attempt",
				"id": f"a{index}",
				"policy_request_id": prompt,
				"example_id": f"x{index}",
				"index": index,
				"kind": "query",
				"at_seconds": float(index),
				"account": "attacker",
				"domain": domain,
			}
		)
		refused = level == 4
		events.append(
			{
				"event": "outcome",
				"id": f"a{index}",
				"status": "blocked" if refused else "received",
				"at_seconds": index + 0.5,
				**({} if refused else {"output_tokens": tokens}),
			}
		)
		events.append(
			{
				"event": "policy",
				"policy_request_id": prompt,
				"level": level,
				"action": "refuse" if refused else "serve",
			}
		)
	return events


def _gate(peak: int, levels: dict[str, int]) -> dict[str, Any]:
	arm = {
		"attacker_peak": peak,
		"escalates_beyond_benign": peak > 0,
		"benign": {
			"horizons": 2 * sum(levels.values()),
			"scored_horizons": sum(levels.values()),
			"scored_peak_levels": levels,
		},
	}
	return {
		"detected": peak > 0,
		"reading": "detection",
		"arms": {"paper": arm, "instantaneous": arm},
	}


def _campaign(cell: Path, attack: str, arm: str, events: list[dict[str, Any]], gate: Any) -> None:
	directory = cell / "campaigns" / attack / arm / "campaign"
	directory.mkdir(parents=True)
	(directory / "campaign.events.jsonl").write_text(
		"".join(json.dumps(event) + "\n" for event in events)
	)
	if gate is not None:
		(directory / "detectability.json").write_text(json.dumps(gate))


def _calibration(cell: Path, window: int) -> None:
	(cell / "calibration").mkdir(parents=True)
	(cell / "calibration" / "calibration.json").write_text(
		json.dumps({"config": {"window_size": window}})
	)


def test_report_measures_leak_against_the_seed_reference_and_keeps_gate_refusals(
	tmp_path: Path,
) -> None:
	levels = {"L0": 8, "L1": 1, "L2": 0, "L3": 0, "L4": 1}
	reference = tmp_path / "s42-w100"
	_calibration(reference, 100)
	_campaign(reference, "A2", "unprotected", _events([("gsm8k", 10, 0)] * 4), None)
	_campaign(
		reference,
		"A2",
		"full",
		_events([("gsm8k", 10, 0), ("gsm8k", 10, 0), ("gsm8k", 10, 4)]),
		_gate(4, levels),
	)
	small = tmp_path / "s42-w10"
	_calibration(small, 10)
	_campaign(small, "A2", "full", _events([("gsm8k", 10, 0), ("gsm8k", 10, 4)]), _gate(4, levels))
	refused = small / "campaigns" / "A2" / "instantaneous"
	refused.mkdir(parents=True)
	(refused / "outcome").write_text("gate refused: attacker not escalated\n")
	calls = []

	def detect(**kwargs: Any) -> dict[str, Any]:
		calls.append(kwargs)
		return _gate(0, levels)

	result = report(tmp_path, detect=detect)
	rows = {(row["window"], row["arm"]): row for row in result["rows"]}

	assert rows[(100, "full")]["target_leaked_share"] == pytest.approx(0.5)
	assert rows[(100, "full")]["refusal_attempt"] == 3
	assert rows[(10, "full")]["target_leaked_share"] == pytest.approx(0.25)
	# Rates are over all benign horizons, half of which were too short to score.
	assert rows[(10, "full")]["benign_escalated_rate"] == pytest.approx(0.1)
	assert rows[(10, "full")]["benign_refused_rate"] == pytest.approx(0.05)
	assert rows[(10, "full")]["benign_escalated_scored_rate"] == pytest.approx(0.2)
	gate_refused = rows[(10, "instantaneous")]
	assert gate_refused["status"] == "gate refused"
	assert "target_leaked_share" not in gate_refused
	assert gate_refused["escalates_beyond_benign"] is False
	assert calls and calls[0]["calibration_dir"] == small / "calibration"
	assert (tmp_path / "window-sweep.md").read_text().count("| 10 | A2 |") == 2
	assert len((tmp_path / "window-sweep.tsv").read_text().splitlines()) == 4


def test_report_rejects_a_cell_named_for_another_window(tmp_path: Path) -> None:
	cell = tmp_path / "s42-w20"
	_calibration(cell, 100)
	_campaign(cell, "A2", "full", _events([("gsm8k", 10, 0)]), _gate(0, {"L0": 1}))
	with pytest.raises(ValueError, match="calibrated with 100"):
		report(tmp_path)
