"""Replay a fixed request stream through one policy and record every decision."""

import json
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np

from harness.calibration import BenignRequest, Calibration, horizon_indices
from harness.encoder import Encoder
from harness.mmd import Array, WindowScorer
from harness.policy import (
	AllowPolicy,
	MMDPolicy,
	Policy,
	QuotaPolicy,
	RatePolicy,
	request_digest,
)
from harness.serialization import detector_text
from harness.shadow import ShadowMonitor, assign, request_domain
from harness.store import MemoryStore, StateStore


def make_policy(
	name: str,
	calibration: Calibration,
	scorer: WindowScorer,
	*,
	accumulator: str = "paper",
	thresholds: Literal["calibrated", "ville"] = "calibrated",
	l4_action: Literal["refuse", "deceive"] = "refuse",
	deception_rate: float = 1.0,
	deception_key: bytes | None = None,
	actions: Literal["graduated", "direct"] = "graduated",
	store: StateStore | None = None,
	request_quota: int | None = None,
) -> Policy:
	config = calibration.config
	calibration.require_current_policy()
	horizon = (config.horizon_seconds, config.horizon_attempts)
	if name == "allow":
		return AllowPolicy(*horizon, store=store)
	if name == "quota":
		return QuotaPolicy(
			request_quota
			if request_quota is not None
			else calibration.baselines["quota"].thresholds[0],
			*horizon,
			store=store,
		)
	if name == "rate":
		if "rate_per_minute" not in calibration.baselines:
			raise ValueError("the calibration has no rate cutoff; its requests had no times")
		return RatePolicy(
			calibration.baselines["rate_per_minute"].thresholds[0], *horizon, store=store
		)
	if name in {"mmd", "hybrid-mmd"}:
		return MMDPolicy(
			calibration,
			scorer,
			accumulator=accumulator,
			thresholds=thresholds,
			l4_action=l4_action,
			deception_rate=deception_rate,
			deception_key=deception_key,
			actions=actions,
			store=store,
			hybrid=name == "hybrid-mmd",
		)
	raise ValueError("policy must be allow, quota, rate, mmd, or hybrid-mmd")


def replay(
	*,
	calibration: Calibration,
	scorer: WindowScorer,
	requests: list[BenignRequest],
	output: Path,
	policy: str,
	accumulator: str = "paper",
	thresholds: Literal["calibrated", "ville"] = "calibrated",
	encoder: Encoder | None = None,
	l4_action: Literal["refuse", "deceive"] = "refuse",
	deception_rate: float = 1.0,
	deception_key: bytes | None = None,
	actions: Literal["graduated", "direct"] = "graduated",
	measure: bool = False,
) -> dict[str, Any]:
	"""Process requests in file order. Requests without a time are spaced one second apart.

	The summary counts, per account horizon, the highest level reached. On benign traffic its
	rates are the account-level false-escalation rates FPR_1 to FPR_4 over all horizons;
	Scored rates use horizons with an exact score for hybrid MMD. Its calibration uses
	all horizons, including accounts that never reach confirmation.
	"""
	store = MemoryStore()
	latencies = []
	cpu_ns = 0
	peak_vector_bytes = 0
	runner = make_policy(
		policy,
		calibration,
		scorer,
		store=store,
		accumulator=accumulator,
		thresholds=thresholds,
		l4_action=l4_action,
		deception_rate=deception_rate,
		deception_key=deception_key,
		actions=actions,
	)
	embeddings = None
	uses_mmd = policy in {"mmd", "hybrid-mmd"}
	if uses_mmd:
		if encoder is None:
			raise ValueError("the mmd policy needs an encoder")
		if policy == "hybrid-mmd" and calibration.hybrid is not None:
			profile = calibration.hybrid.settings.layout(scorer.window_size)
			if profile.seconds and any(r.time is None for r in requests):
				raise ValueError("time-based screening needs request times")
		task = calibration.config.task
		embeddings = encoder.encode([detector_text(task, request.text) for request in requests])
	peaks: list[int] = []
	unit_of: dict[str, int] = {}
	scored: set[int] = set()
	promoted: dict[int, str] = {}
	windows = 0
	deceived = 0
	output.parent.mkdir(parents=True, exist_ok=True)
	# Replay owns a private store. Avoid copying every account on every request.
	with output.open("w", encoding="utf-8") as sink, store.transaction() as tx:
		for index, request in enumerate(requests):
			now = request.time if request.time is not None else float(index)
			if measure:
				start = time.perf_counter_ns()
				cpu = time.process_time_ns()
			decision = runner.admit_in_transaction(
				tx,
				request.account,
				request.text,
				now,
				embedding=None if embeddings is None else embeddings[index],
			)
			if measure:
				cpu_ns += time.process_time_ns() - cpu
				latencies.append(time.perf_counter_ns() - start)
				state = store.accounts[request.account]
				size = sum(v.nbytes for v in state.buffer)
				if state.screen is not None:
					size += state.screen.total.nbytes * (1 + len(state.screen.history))
				peak_vector_bytes = max(peak_vector_bytes, size)
			if decision.attempt == 1:
				unit_of[request.account] = len(peaks)
				peaks.append(0)
			unit = unit_of[request.account]
			peaks[unit] = max(peaks[unit], decision.level)
			deceived += decision.deceive
			if decision.window_completed:
				windows += 1
			# A hybrid account can screen for many attempts without an exact score.
			if decision.window_completed or (
				policy != "hybrid-mmd" and decision.attempt >= calibration.config.window_size
			):
				scored.add(unit)
			record = {
				"index": index,
				"account": decision.account,
				"attempt": decision.attempt,
				"level": decision.level,
				"action": decision.action,
				"release_at": decision.release_at,
				"window_completed": decision.window_completed,
				"p_value": decision.p_value,
				"statistic": decision.statistic,
				"deceive": decision.deceive,
			}
			if decision.hybrid is not None:
				record["hybrid"] = decision.hybrid
				if reason := decision.hybrid["confirmation"]:
					promoted[unit] = reason
			sink.write(json.dumps(record) + "\n")
	units = len(peaks)
	levels = (
		{1, 2, 3, 4}
		if uses_mmd and actions == "graduated"
		else ({4} if policy != "allow" else set())
	)
	return {
		"horizon_policy": calibration.horizon_policy,
		"policy": policy,
		"accumulator": accumulator if uses_mmd else None,
		"actions": actions if uses_mmd else None,
		"thresholds": thresholds if uses_mmd else None,
		"requests": len(requests),
		"horizons": units,
		"unscored_horizons": units - len(scored) if policy != "allow" else None,
		"windows": windows,
		**(
			{
				"cpu_ms": cpu_ns / 1e6,
				"p95_ms": float(np.percentile(latencies, 95)) / 1e6,
				"peak_account_vector_bytes": peak_vector_bytes,
			}
			if measure and latencies
			else {}
		),
		**(
			{
				"hybrid": {
					"qualified": False,
					"flagged_horizons": sum(reason == "flag" for reason in promoted.values()),
					"audited_horizons": sum(reason == "audit" for reason in promoted.values()),
					"confirmed_scoring_horizons": len(scored),
				}
			}
			if policy == "hybrid-mmd"
			else {}
		),
		"l4_action": l4_action if uses_mmd else None,
		"deceived": deceived,
		"implemented_levels": sorted(levels),
		"reached": {
			f"L{level}": sum(peak >= level for peak in peaks) if level in levels else None
			for level in range(1, 5)
		},
		"reached_rate": {
			f"L{level}": sum(peak >= level for peak in peaks) / units
			if units and level in levels
			else None
			for level in range(1, 5)
		},
		# Separate diagnostic denominator for horizons that reached scoring.
		"reached_rate_scored": {
			f"L{level}": sum(peaks[unit] >= level for unit in scored) / len(scored)
			if scored and level in levels
			else None
			for level in range(1, 5)
		},
		"output": str(output),
	}


def shadow_check(
	*,
	calibration: Calibration,
	requests: list[BenignRequest],
	embeddings: Array,
	reorder: Literal["none", "topic"] = "none",
) -> dict[str, Any]:
	"""Replay requests through the shadow scorers only and summarize both scores per horizon.

	`embeddings` holds one row per request. With reorder="topic", each account horizon is sent
	grouped by domain and then by coverage cell, as the order-only evasion probes did, while
	keeping its original arrival times. Coverage must not change; conditional windows may.
	No policy runs, so no level or action is produced.
	"""
	shadow = calibration.shadow
	if shadow is None:
		raise ValueError("the calibration has no shadow scorers; recalibrate with --shadow")
	config = calibration.config
	monitor = ShadowMonitor(
		shadow,
		task=config.task,
		window_size=config.window_size,
		scales=config.scales,
		distinct_prompts=config.distinct_prompts,
	)
	cells = assign(embeddings, monitor.centroids)
	units: list[dict[str, Any]] = []
	for members in horizon_indices(requests, config.horizon_seconds, config.horizon_attempts):
		if reorder == "topic":
			members = sorted(
				members,
				key=lambda i: (request_domain(config.task, requests[i].text), int(cells[i]), i),
			)
		account = requests[members[0]].account
		horizon = float(len(units))
		report: dict[str, Any] = {}
		windows: dict[str, list[dict[str, Any]]] = {}
		for index in members:
			report = monitor.observe(
				account,
				horizon,
				requests[index].text,
				embeddings[index],
				request_digest(requests[index].text),
			)
			if report["conditional"] is not None:
				windows.setdefault(report["conditional"]["domain"], []).append(
					report["conditional"]
				)
		units.append(
			{
				"account": account,
				"requests": len(members),
				"coverage": report["coverage"],
				"conditional": {
					domain: _window_summary(rows) for domain, rows in sorted(windows.items())
				},
			}
		)
		monitor.accounts.pop(account, None)
	return {
		"version": shadow.version,
		"reorder": reorder,
		"requests": len(requests),
		"horizons": len(units),
		"minimum_null": shadow.minimum_null,
		"domains": {
			domain: {
				"null_windows": len(fitted.null_scores),
				"independent_windows": fitted.independent_windows,
				"abstain": fitted.abstain,
			}
			for domain, fitted in shadow.domains.items()
		},
		"units": units,
	}


def _window_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
	scored = [row for row in rows if row["abstain"] is None]
	p_values = sorted(row["p_value"] for row in scored)
	scores = sorted(row["score"] for row in scored)
	return {
		"windows": len(rows),
		"abstain": rows[0]["abstain"] if not scored else None,
		"p_value_min_median_max": [p_values[0], float(np.median(p_values)), p_values[-1]]
		if p_values
		else None,
		"score_median": float(np.median(scores)) if scores else None,
	}
