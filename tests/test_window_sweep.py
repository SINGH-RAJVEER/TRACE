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


def test_live_hybrid_unknown_tokens_and_gate_refusals_stay_unknown(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	from distillation import hybrid_study

	monkeypatch.setattr(hybrid_study, "SEEDS", (42,))
	rows: list[dict[str, Any]] = [
		{
			"seed": 42,
			"arm": "unprotected",
			"campaign": {
				"summary": {"released_tokens": 80},
				"by_domain": {"gsm8k": {"tokens": 40}},
			},
			"utility": {"released_tokens": 100},
		},
		{
			"seed": 42,
			"arm": "H6-paper",
			"campaign": {"summary": {"released_tokens": 20}, "by_domain": {"gsm8k": {"tokens": 8}}},
			"utility": {"released_tokens": 90},
		},
		{"seed": 42, "arm": "H4-paper", "campaign": None, "utility": {"released_tokens": None}},
		{
			"seed": 42,
			"arm": "H1-paper",
			"campaign": {
				"summary": {"released_tokens": None},
				"by_domain": {"gsm8k": {"unknown_tokens": 1}},
			},
			"utility": {"released_tokens": 95},
		},
	]
	hybrid_study.live_shares(rows)
	assert rows[1]["gsm8k_token_share"] == 0.2 and rows[1]["total_token_share"] == 0.25
	assert rows[1]["benign_token_delta"] == -10
	assert rows[2]["benign_token_delta"] is None
	assert all(r["gsm8k_token_share"] is None and r["total_token_share"] is None for r in rows[2:])


def test_hybrid_selection_and_preflight_are_isolated(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	from distillation import hybrid_study as study

	monkeypatch.setattr(study, "SEEDS", (42,))
	monkeypatch.setattr(study, "study", lambda *args, **kwargs: pytest.fail("unexpected launcher"))
	for role in study.ROLES:
		study.write(tmp_path / "inputs/s42/benign" / f"{role}.detector.jsonl", {})
	rows = []
	for arm in ("W100-paper", "W100-instantaneous", "H6-buffered-paper"):
		key, acc = arm.rsplit("-", 1)
		cell = tmp_path / "offline/s42" / key
		path = cell / "calibration/calibration.json"
		study.write(path, {"key": key})
		row = {"seed": 42, "arm": arm}
		rows.append(row)
		study.write(
			cell / f"{acc}.json", {"binding": {"calibration": study.digest(path)}, "rows": [row]}
		)
	study.write(
		tmp_path / "comparison.json",
		{
			"summary": [
				{"arm": "H6-buffered-paper", "within_benign_targets": True},
				{"arm": "H1-paper", "within_benign_targets": False},
			],
			"rows": rows,
		},
	)
	with pytest.raises(ValueError, match="benign targets"):
		study.freeze(tmp_path, ["H1-paper"])
	study.freeze(tmp_path, ["H6-buffered-paper"])
	assert json.loads((tmp_path / "finalists.json").read_text())["arms"] == [r["arm"] for r in rows]
	with pytest.raises(FileExistsError):
		study.freeze(tmp_path, ["H6-buffered-paper"])
	(tmp_path / "offline/s42/W100/calibration/calibration.json").write_text("{}")
	with pytest.raises(ValueError, match="calibration changed"):
		study.live(tmp_path)
	assert not (tmp_path / "held").exists()
