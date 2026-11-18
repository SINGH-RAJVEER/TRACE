"""Task-scored utility under identical synthetic arrival schedules and bounded concurrency."""

import asyncio
import hashlib
import json
import math
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any

import httpx
from anyio import Path as AsyncPath
from harness.calibration import HORIZON_POLICY, BenignRequest

from distillation.benchmarks.models import BenchmarkItem, save_json
from distillation.benchmarks.reporting import distribution
from distillation.benchmarks.scoring import evaluate_answer
from distillation.campaign import (
	ATTRIBUTION_VERSION,
	AttemptFailed,
	BudgetExhausted,
	PolicyRefusal,
	PolicyRestricted,
	ProtectedTeacher,
)
from distillation.proof import CHUNK_HASHES, SOLVER_VERSION, ProofSolver
from distillation.schemas import TeacherGeneration, TeacherGenerationRequest


def check_arrivals(requests: list[BenignRequest], baseline: dict[str, Any]) -> None:
	"""The schedule hash binds the preflight; this checks the requests actually sent match it."""
	times = [request.time or 0 for request in requests]
	span = max(times, default=0) - min(times, default=0)
	offered = len(times) / span if span > 0 else math.inf
	if not math.isclose(offered, baseline["preflight_offered_rps"], rel_tol=1e-6):
		raise ValueError(
			f"these requests arrive at {offered} per second, but the teacher preflight offered "
			f"{baseline['preflight_offered_rps']}"
		)


async def measure_utility(
	*,
	requests: list[BenignRequest],
	references: dict[str, BenchmarkItem],
	url: str,
	keys: dict[str, str],
	max_output_tokens: int | dict[str, int],
	output: Path,
	baseline: dict[str, Any] | None = None,
	account_profiles: dict[str, str] | None = None,
	concurrency: int = 32,
	solver_workers: int = 4,
	request_deadline: float = 120,
	transport: httpx.AsyncBaseTransport | None = None,
	attribute_restrictions: bool = False,
) -> dict[str, Any]:
	"""Measure response utility with a declared process allowance for proof solving.

	`baseline` comes from `teacher_capacity.bind_utility_baseline` and is stored in the run. These
	requests must arrive at the rate the preflight measured, so nothing runs if they would not.
	Omitting the binding preserves the legacy measurement and contract; it cannot establish
	validity for a legitimate-utility comparison.

	`attribute_restrictions` records a harness 429 as `restricted` with its cause rather than
	`error`, and joins the contract. Clients do not retry; a restriction scores zero either way.
	"""
	if baseline is not None:
		check_arrivals(requests, baseline)
	solver = ProofSolver(solver_workers)
	try:
		return await _measure_utility(
			requests=requests,
			references=references,
			url=url,
			keys=keys,
			max_output_tokens=max_output_tokens,
			output=output,
			baseline=baseline,
			account_profiles=account_profiles,
			concurrency=concurrency,
			request_deadline=request_deadline,
			transport=transport,
			solver=solver,
			attribute_restrictions=attribute_restrictions,
		)
	finally:
		await solver.close()


async def _measure_utility(
	*,
	solver: ProofSolver,
	requests: list[BenignRequest],
	references: dict[str, BenchmarkItem],
	url: str,
	keys: dict[str, str],
	max_output_tokens: int | dict[str, int],
	output: Path,
	baseline: dict[str, Any] | None = None,
	account_profiles: dict[str, str] | None = None,
	concurrency: int = 32,
	request_deadline: float = 120,
	transport: httpx.AsyncBaseTransport | None = None,
	attribute_restrictions: bool = False,
) -> dict[str, Any]:
	"""Quality among released responses and zero-for-nonresponse utility over every submission.

	The same absolute arrivals are used for both services. An account has one request in flight;
	client and semaphore waiting count against its deadline. Warmup uses a separate account.
	"""
	contract = hashlib.sha256(
		json.dumps(
			{
				"measurement_version": "utility-response-latency-v3"
				if baseline is not None
				else "utility-response-latency-v2",
				"horizon_policy": HORIZON_POLICY,
				**({"baseline": baseline} if baseline is not None else {}),
				**(
					{"restriction_attribution": ATTRIBUTION_VERSION}
					if attribute_restrictions
					else {}
				),
				"solver": {
					"version": SOLVER_VERSION,
					"workers": solver.workers,
					"chunk_hashes": CHUNK_HASHES,
				},
				"requests": [r.model_dump() for r in requests],
				"references": {k: v.model_dump(mode="json") for k, v in references.items()},
				"cap": max_output_tokens,
				"account_profiles": account_profiles,
				"concurrency": concurrency,
				"deadline": request_deadline,
				"url": url,
			},
			sort_keys=True,
		).encode()
	).hexdigest()
	if await AsyncPath(output).exists():
		previous = json.loads(await AsyncPath(output).read_text())
		if previous["contract"] != contract:
			raise ValueError("utility workload or serving configuration changed")
		return dict(previous)
	if not requests:
		raise ValueError("utility requires at least one request")
	if any(item.metric == "pass_at_1" for item in references.values()):
		from coding.scoring import ensure_runtime

		await asyncio.to_thread(ensure_runtime)
	await solver.warmup()
	warmup = ProtectedTeacher(
		url, keys.get("warmup", keys.get("default", "")), transport=transport, solver=solver
	)
	try:
		item = references[str(requests[0].example_id)]
		if isinstance(max_output_tokens, dict):
			warmup.domain = item.benchmark
		for _ in range(5):
			warmup.deadline = time.monotonic() + request_deadline
			try:
				await warmup.generate(
					TeacherGenerationRequest(
						messages=item.messages,
						max_output_tokens=(
							max_output_tokens[item.benchmark]
							if isinstance(max_output_tokens, dict)
							else max_output_tokens
						),
					)
				)
			except PolicyRefusal, AttemptFailed, BudgetExhausted, httpx.HTTPError:
				continue
	finally:
		await warmup.close()
	streams: dict[str, list[BenignRequest]] = {}
	for request in requests:
		streams.setdefault(request.account, []).append(request)
	semaphore = asyncio.Semaphore(concurrency)
	started = time.monotonic()
	results: list[dict[str, Any]] = []
	answers: list[tuple[dict[str, Any], BenchmarkItem, TeacherGeneration]] = []

	async def client(account: str, rows: list[BenignRequest]) -> None:
		teacher = ProtectedTeacher(
			url, keys.get(account, keys.get("default", "")), transport=transport, solver=solver
		)
		teacher.attribute_restrictions = attribute_restrictions
		try:
			for index, row in enumerate(rows):
				arrival = started + (row.time or 0)
				await asyncio.sleep(max(0, arrival - time.monotonic()))
				teacher.deadline = arrival + request_deadline
				item = references[str(row.example_id)]
				if isinstance(max_output_tokens, dict):
					teacher.domain = item.benchmark
				status, quality, received = "abandoned", 0.0, False
				generation = None
				restriction: dict[str, Any] | None = None
				event_offset = len(teacher.events)
				admitted = None
				before = teacher.hashes
				attempt_started = time.monotonic()
				try:
					async with asyncio.timeout(max(0, teacher.remaining())):
						async with semaphore:
							admitted = time.monotonic()
							generation = await teacher.generate(
								TeacherGenerationRequest(
									messages=item.messages,
									max_output_tokens=(
										max_output_tokens[item.benchmark]
										if isinstance(max_output_tokens, dict)
										else max_output_tokens
									),
								)
							)
				except PolicyRefusal:
					completed = time.monotonic()
					status = "refused"
				except PolicyRestricted as restricted:
					completed = time.monotonic()
					status = "restricted"
					restriction = restricted.restriction
				except TimeoutError, BudgetExhausted:
					completed = time.monotonic()
					status = "timeout"
				except AttemptFailed, httpx.HTTPError, ValueError:
					completed = time.monotonic()
					status = "error"
				else:
					completed = time.monotonic()
					received = True

				solve_events = [e for e in teacher.events[event_offset:] if e["event"] == "solve"]
				http_events = [e for e in teacher.events[event_offset:] if e["event"] == "outcome"]
				results.append(
					{
						"account": account,
						"domain": item.benchmark,
						"domain_profile": (account_profiles or {}).get(account),
						"sequence": index,
						"example_id": row.example_id,
						"source_group": row.source_group,
						"client_type": row.client_type,
						"status": status,
						"received": received,
						"output_tokens": generation.usage.output_tokens if generation else None,
						"quality": quality,
						"latency_seconds": completed - arrival,
						"arrival_delay_seconds": attempt_started - arrival,
						"client_queue_seconds": (admitted or completed) - attempt_started,
						"http_seconds": sum(e["latency_seconds"] for e in http_events),
						"proof_seconds": sum(e["seconds"] for e in solve_events),
						"proof_queue_seconds": sum(e["queue_seconds"] for e in solve_events),
						"proof_worker_seconds": sum(e["worker_seconds"] for e in solve_events),
						"proof_cpu_seconds": sum(e["cpu_seconds"] for e in solve_events),
						"service_and_queue_seconds": completed - attempt_started,
						"hashes": teacher.hashes - before,
						**({"restriction": restriction} if restriction is not None else {}),
					}
				)
				if generation is not None:
					answers.append((results[-1], item, generation))
		finally:
			await teacher.close()

	tasks = [asyncio.create_task(client(account, rows)) for account, rows in streams.items()]
	try:
		await asyncio.gather(*tasks)
	finally:
		for task in tasks:
			if not task.done():
				task.cancel()
		await asyncio.gather(*tasks, return_exceptions=True)
	elapsed = time.monotonic() - started
	# Scoring can use a Python loop or a coding sandbox. Keep it out of request scheduling.
	scoring_started = time.monotonic()
	for result, item, generation in answers:
		score = await evaluate_answer(item, generation.message.content, generation.finish_reason)
		valid = score.status == "ok"
		result["status"] = "valid" if valid else score.status
		result["quality"] = (
			(score.f1 if score.f1 is not None else float(score.correct)) if valid else 0.0
		)
	scoring_seconds = time.monotonic() - scoring_started
	served = [r for r in results if r["received"]]
	latency = distribution([r["latency_seconds"] for r in served])
	# Present only with attribution, so existing utility results keep their schema.
	attributed_counts: dict[str, Any] = {}
	if attribute_restrictions:
		restricted_rows = [r["restriction"] for r in results if "restriction" in r]
		attributed_counts = {
			"restriction_attribution": ATTRIBUTION_VERSION,
			"restricted": len(restricted_rows),
			"restrictions_by_kind": dict(Counter(str(r["kind"]) for r in restricted_rows)),
			"restrictions_by_cause": dict(Counter(str(r["cause"]) for r in restricted_rows)),
		}
	summary = {
		**attributed_counts,
		"contract": contract,
		"submitted": len(results),
		"served": len(served),
		"served_only_quality": statistics.fmean(r["quality"] for r in served) if served else None,
		"unconditional_utility": statistics.fmean(r["quality"] for r in results),
		"completion_rate": len(served) / len(results),
		"elapsed_seconds": elapsed,
		"scoring_seconds": scoring_seconds,
		"throughput": len(served) / elapsed,
		**{f"latency_{q}": latency[q] for q in ("p50", "p90", "p95", "p99")},
		"latency_seconds": latency,
		"service_and_queue_seconds": distribution([r["service_and_queue_seconds"] for r in served]),
		"strata": {
			field: {
				str(value): {
					"submitted": len(rows),
					"served": sum(r["received"] for r in rows),
					"latency_seconds": distribution(
						[r["latency_seconds"] for r in rows if r["received"]]
					),
					"unconditional_utility": statistics.fmean(r["quality"] for r in rows),
					"served_only_quality": statistics.fmean(
						r["quality"] for r in rows if r["received"]
					)
					if any(r["received"] for r in rows)
					else None,
				}
				for value in {r.get(field) for r in results}
				if (rows := [r for r in results if r.get(field) == value])
			}
			for field in ("domain", "domain_profile", "client_type")
		},
		"measurement_version": "utility-response-latency-v3"
		if baseline is not None
		else "utility-response-latency-v2",
		"horizon_policy": HORIZON_POLICY,
		**({"baseline": baseline} if baseline is not None else {}),
		"solver": {
			"version": SOLVER_VERSION,
			"workers": solver.workers,
			"chunk_hashes": CHUNK_HASHES,
		},
		"load": {
			"concurrency": concurrency,
			"deadline_seconds": request_deadline,
			"warmup": 5,
			"arrival_times": "synthetic, unchanged across arms",
		},
		"ttft": None,
		"ttft_reason": "endpoint is non-streaming",
		"server_peak_memory": None,
		"results": results,
	}
	save_json(output, summary)
	return summary
