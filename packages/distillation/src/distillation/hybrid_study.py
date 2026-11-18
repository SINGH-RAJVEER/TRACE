"""Compare MMD policies on identical frozen inputs before selecting live finalists."""

import argparse
import csv
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from harness.calibration import (
	BenignRequest,
	Calibration,
	HarnessConfig,
	HybridConfig,
	calibrate,
	load_calibration,
	requests_sha256,
	save_calibration,
	validate_separation,
)
from harness.encoder import BGE_MODEL, BGE_REVISION, BGEEncoder, Encoder
from harness.hybrid import PROFILES
from harness.mmd import WindowScorer
from harness.replay import replay

from distillation.campaign_summary import read_events
from distillation.detectability_gate import CachedEncoder, schedule_requests
from distillation.io import read_jsonl
from distillation.schemas import GatewayRequest
from distillation.window_sweep import _campaign

SEEDS = (42, 43, 44)
PRIMARY = ("A2", "A5")
ATTACKS = (*PRIMARY, "A1", "A3", "A4", "A6", "A7")
FIXED = (10, 15, 20, 25, 30, 50, 75, 100)
ROLES = ("fitting", "score_calibration", "policy_calibration", "benign_test")
Row = dict[str, Any]


def candidates() -> dict[str, tuple[int, HybridConfig | None]]:
	result: dict[str, tuple[int, HybridConfig | None]] = {f"W{w}": (w, None) for w in FIXED}
	for name, profile in PROFILES.items():
		for buffered in (False, True):
			key = name + ("-buffered" if buffered else "")
			result[key] = (profile.exact, HybridConfig(profile=name, buffered=buffered))
	return result


def write(path: Path, data: Any) -> None:
	path.parent.mkdir(parents=True, exist_ok=True)
	tmp = path.with_suffix(".tmp")
	tmp.write_text(json.dumps(data, indent="\t", allow_nan=False) + "\n")
	tmp.replace(path)


def digest(path: Path) -> str:
	return hashlib.sha256(path.read_bytes()).hexdigest()


def price_key(query: GatewayRequest) -> str:
	return hashlib.sha256(query.prompt.model_dump_json().encode()).hexdigest()


def pricing(directory: Path, seed: int) -> dict[str, int]:
	"""Use only exact scheduled prompt matches from a same-seed exploratory reference."""
	prices = {}
	for path in sorted(
		(directory / "campaigns").glob("*/unprotected/campaign/campaign.events.jsonl")
	):
		source = directory / "schedules" / path.parents[2].name
		_, manifest = schedule_requests(source)
		if manifest["seed"] != seed or manifest["attacker_partition"] != "exploratory":
			raise ValueError("reference must match the exploratory seed")
		queries = {
			q.request_id: price_key(q)
			for q in read_jsonl(source / "requests.jsonl", GatewayRequest)
		}
		events = read_events(path)
		attempts = {e["id"]: e for e in events if e["event"] == "attempt"}
		for event in events:
			if (
				event["event"] == "outcome"
				and event.get("status") == "received"
				and event.get("output_tokens") is not None
			):
				attempt = attempts[event["id"]]
				prices[queries[attempt["scheduled_id"]]] = int(event["output_tokens"])
	if not prices:
		raise ValueError(f"no usable reference in {directory}")
	return prices


def metrics(
	path: Path,
	summary: Row,
	requests: list[BenignRequest],
	schedule: list[GatewayRequest],
	prices: dict[str, int],
	size: int,
) -> Row:
	rows = [json.loads(line) for line in path.read_text().splitlines()]
	peaks: dict[str, int] = {}
	scales: Counter[str] = Counter()
	waiting: dict[str, int] = {}
	delays = []
	audited = set()
	accounts = set()
	flagged = set()
	full_windows = 0
	for r in rows:
		account = r["account"]
		accounts.add(account)
		peaks[account] = max(peaks.get(account, 0), r["level"])
		if r["attempt"] == 1:
			waiting.pop(account, None)
		full_windows += r["attempt"] % size == 0
		info = r.get("hybrid", {})
		if info.get("confirmation") == "audit":
			audited.add(account)
		if info.get("confirmation") == "flag" and info["screen_score"] is not None:
			scales[str(info["screen_scale"])] += 1
			flagged.add(account)
			waiting[account] = r["attempt"]
		if r["window_completed"] and account in waiting:
			delays.append(r["attempt"] - waiting.pop(account))

	def first(level: int) -> int | None:
		return next((r["index"] + 1 for r in rows if r["level"] >= level), None)

	out: Row = {
		"peak": max(peaks.values(), default=0),
		"first_alert": first(1),
		"first_refusal": first(4),
		"refused_requests": sum(r["action"] == "refuse" for r in rows),
		"exact_windows": summary["windows"],
		"windows_saved_vs_exhaustive": full_windows - summary["windows"],
		"cpu_ms": summary["cpu_ms"],
		"p95_ms": summary["p95_ms"],
		"peak_account_vector_bytes": summary["peak_account_vector_bytes"],
	}
	if "hybrid" in summary:
		counts = summary["hybrid"]
		promoted = counts["flagged_horizons"] + counts["audited_horizons"]
		out.update(
			counts,
			promotion_rate=promoted / summary["horizons"],
			screen_unflagged_accounts=sorted(accounts - flagged - audited),
			trigger_scales=dict(scales),
			mean_confirmation_delay=statistics.mean(delays) if delays else None,
			promoted_without_score=promoted - counts["confirmed_scoring_horizons"],
		)
	if not schedule:
		by_type: dict[str, list[int]] = defaultdict(list)
		for account, kind in {q.account: q.client_type or "unknown" for q in requests}.items():
			by_type[kind].append(peaks[account])
		out["client_types"] = {
			kind: {
				"accounts": len(values),
				"escalated": sum(x >= 1 for x in values),
				"refused": sum(x == 4 for x in values),
			}
			for kind, values in by_type.items()
		}
		out.update(
			gate_rates=summary["reached_rate"]
			if "hybrid" in summary
			else summary["reached_rate_scored"],
			horizons=summary["horizons"],
			escalation=summary["reached_rate"]["L1"],
			refusal=summary["reached_rate"]["L4"],
			restriction=summary["reached_rate"]["L2"],
			request_loss=out["refused_requests"] / len(requests),
		)
		return out
	if len(schedule) != len(rows):
		raise ValueError("schedule and replay differ in length")
	for prefix, domain in (("", ""), ("target_", "gsm8k")):
		items = [
			(r, q) for r, q in zip(rows, schedule, strict=True) if not domain or q.domain == domain
		]
		allowed = [q for r, q in items if r["action"] != "refuse"]
		out[prefix + "before_first_refusal"] = sum(
			r["index"] + 1 < (out["first_refusal"] or len(rows) + 1) for r, _ in items
		)
		out[prefix + "requests"] = len(items)
		out[prefix + "allowed"] = len(allowed)
		out[prefix + "share"] = len(allowed) / len(items) if items else None

		def price(q: GatewayRequest) -> int | None:
			return prices.get(price_key(q)) if prices else None

		known = bool(items) and all(price(q) is not None for _, q in items)
		total = sum(price(q) or 0 for _, q in items) if known else None
		leaked = sum(price(q) or 0 for q in allowed) if known else None
		out[prefix + "estimated_tokens"] = leaked
		out[prefix + "estimated_token_share"] = (
			leaked / total if total and leaked is not None else None
		)
	return out


def evaluate(
	cal: Calibration,
	scorer: WindowScorer,
	encoder: Encoder,
	accumulator: str,
	requests: list[BenignRequest],
	schedule: list[GatewayRequest],
	prices: dict[str, int],
) -> Row:
	with tempfile.TemporaryDirectory() as tmp:
		path = Path(tmp) / "decisions.jsonl"
		summary = replay(
			calibration=cal,
			scorer=scorer,
			encoder=encoder,
			requests=requests,
			output=path,
			policy="hybrid-mmd" if cal.hybrid else "mmd",
			accumulator=accumulator,
			measure=True,
		)
		return metrics(path, summary, requests, schedule, prices, cal.config.window_size)


def offline_seed(root: Path, seed: int, encoder: Encoder, reference: Path | None) -> list[Row]:
	source = root / "inputs" / f"s{seed}"
	roles = {
		name: [
			BenignRequest.model_validate_json(line)
			for line in (source / "benign" / f"{name}.detector.jsonl").read_text().splitlines()
			if line.strip()
		]
		for name in ROLES
	}
	validate_separation(roles)
	held = roles.pop("benign_test")
	prices = {}
	if reference:
		ref = reference / f"s{seed}"
		if not ref.exists():
			ref = reference / f"s{seed}-w100"
		prices = pricing(ref, seed)
	role_hashes = {k: requests_sha256(v) for k, v in roles.items()}
	held_hash = requests_sha256(held)
	schedules = {}
	for attack in ATTACKS:
		path = source / "schedules" / attack
		requests, manifest = schedule_requests(path)
		if (
			manifest["attacker_partition"] != "exploratory"
			or manifest["seed"] != seed
			or manifest["attack"] != attack
		):
			raise ValueError("offline screening requires matched exploratory inputs")
		rows = sorted(read_jsonl(path / "requests.jsonl", GatewayRequest), key=lambda q: q.time)
		if (
			not requests
			or requests[-1].time is None
			or requests[-1].time >= manifest["deadline_seconds"]
		):
			raise ValueError(f"empty or truncated schedule for {attack}")
		if not any(q.domain == "gsm8k" for q in rows[: len(requests)]):
			raise ValueError(f"missing GSM8K prompts for {attack}")
		schedules[attack] = (requests, rows[: len(requests)], digest(path / "manifest.json"))
	result = []
	for key, (size, settings) in candidates().items():
		cell = root / "offline" / f"s{seed}" / key
		directory = cell / "calibration"
		if not (directory / "calibration.json").exists():
			cal, refs = calibrate(
				config=HarnessConfig(task="gateway", window_size=size, seed=seed),
				encoder=encoder,
				hybrid=settings,
				fitting=roles["fitting"],
				score_calibration=roles["score_calibration"],
				policy_calibration=roles["policy_calibration"],
			)
			save_calibration(directory, cal, refs)
		cal, scorer = load_calibration(directory)
		if (
			cal.config.window_size != size
			or cal.config.seed != seed
			or (cal.hybrid.settings if cal.hybrid else None) != settings
			or any(cal.sha256[k] != v for k, v in role_hashes.items())
			or cal.encoder != encoder.identity()
		):
			raise ValueError(f"stale calibration in {cell}")
		for accumulator in ("paper", "instantaneous"):
			arm = key + "-" + accumulator
			binding = {
				"calibration": digest(directory / "calibration.json"),
				"held": held_hash,
				"schedules": {a: s[2] for a, s in schedules.items()},
				"prices": hashlib.sha256(json.dumps(prices, sort_keys=True).encode()).hexdigest(),
			}
			report = cell / f"{accumulator}.json"
			if report.exists():
				old = json.loads(report.read_text())
				if old["binding"] != binding:
					raise ValueError(f"changed inputs in {cell}, use a new study directory")
				result.extend(old["rows"])
				continue
			benign = evaluate(cal, scorer, encoder, accumulator, held, [], {})
			arm_rows = []
			for attack, (requests, schedule, _) in schedules.items():
				row = evaluate(cal, scorer, encoder, accumulator, requests, schedule, prices)
				rate = benign["gate_rates"].get(f"L{row['peak']}")
				arm_rows.append(
					dict(
						seed=seed,
						arm=arm,
						attack=attack,
						primary=attack in PRIMARY,
						benign=benign,
						alerted=row["peak"] > 0,
						detected=rate is not None and rate < cal.config.level_targets[0],
						**row,
					)
				)
			write(report, {"binding": binding, "rows": arm_rows})
			result.extend(arm_rows)
	return result


def summarize(rows: list[Row]) -> list[Row]:
	# Use tokens only when the entire comparison has matched pricing.
	priced = all(r["target_estimated_token_share"] is not None for r in rows)
	metric = "target_estimated_token_share" if priced else "target_share"
	by_arm: dict[str, list[Row]] = defaultdict(list)
	for row in rows:
		by_arm[row["arm"]].append(row)
	result = []
	for arm, group in sorted(by_arm.items()):
		primary = [r for r in group if r["primary"]]
		eligible = all(
			r["benign"]["refusal"] <= 0.01 and r["benign"]["escalation"] <= 0.10 for r in group
		)
		entry: Row = {
			"arm": arm,
			"within_benign_targets": eligible,
			"metric": metric,
			"worst_target_share": max(r[metric] for r in group),
			"worst_primary_share": max(r[metric] for r in primary),
			"max_benign_refusal": max(r["benign"]["refusal"] for r in group),
			"max_benign_escalation": max(r["benign"]["escalation"] for r in group),
			"mean_cpu_ms": statistics.mean(r["cpu_ms"] for r in group),
			"primary_gate_passes": sum(r["detected"] for r in primary),
			"robustness_gate_passes": sum(r["detected"] for r in group if not r["primary"]),
			"attacks": {},
		}
		for attack in ATTACKS:
			subset = [r for r in group if r["attack"] == attack]
			if sorted(r["seed"] for r in subset) != list(SEEDS):
				raise ValueError("incomplete comparison")
			stats = {}
			for field in (
				"share",
				"target_share",
				"estimated_token_share",
				"target_estimated_token_share",
				"first_alert",
				"first_refusal",
				"exact_windows",
				"p95_ms",
				"cpu_ms",
				"peak_account_vector_bytes",
			):
				values = [r[field] for r in subset if r[field] is not None]
				stats[field] = (
					{
						"n": len(values),
						"mean": statistics.mean(values),
						"min": min(values),
						"max": max(values),
					}
					if values
					else None
				)
			stats["seeds_alerted"] = sum(r["alerted"] for r in subset)
			stats["seeds_passing_gate"] = sum(r["detected"] for r in subset)
			entry["attacks"][attack] = stats
		result.append(entry)
	return sorted(
		result,
		key=lambda r: (
			not r["within_benign_targets"],
			r["worst_target_share"],
			r["worst_primary_share"],
			r["mean_cpu_ms"],
		),
	)


def offline(root: Path, reference: Path | None) -> None:
	identity = {
		"model": BGE_MODEL,
		"revision": BGE_REVISION,
		"max_tokens": 512,
		"pooling": "cls",
		"normalized": True,
		"device": "cpu",
	}
	encoder = CachedEncoder(root / "cache", identity, lambda: BGEEncoder(device="cpu"))
	rows = [row for seed in SEEDS for row in offline_seed(root, seed, encoder, reference)]
	summary = summarize(rows)
	write(root / "comparison.json", {"qualified": False, "summary": summary, "rows": rows})
	with (root / "comparison.tsv").open("w") as output:
		writer = csv.DictWriter(
			output, fieldnames=sorted(set().union(*(r.keys() for r in rows))), delimiter="\t"
		)
		writer.writeheader()
		for row in rows:
			writer.writerow(
				{k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in row.items()}
			)
	lines = [
		"# Exploratory replay",
		"",
		(
			"Shares estimate GSM8K tokens from matched references."
			if summary[0]["metric"] == "target_estimated_token_share"
			else "Shares count non-refused GSM8K prompts, including challenges."
		),
		"Cost excludes embedding and serving. All results are exploratory.",
		"",
		"| Arm | Within benign targets | Worst share | Worst A2/A5 | "
		"Benign L1+ max | Benign L4 max | A2/A5 passes | Other passes | Mean CPU ms |",
		"|---|---|---|---|---|---|---|---|---|",
	]
	for r in summary:
		lines.append(
			f"| {r['arm']} | {r['within_benign_targets']} | {r['worst_target_share']:.2%} | "
			f"{r['worst_primary_share']:.2%} | {r['max_benign_escalation']:.2%} | "
			f"{r['max_benign_refusal']:.2%} | {r['primary_gate_passes']}/6 | "
			f"{r['robustness_gate_passes']}/15 | {r['mean_cpu_ms']:.1f} |"
		)
	(root / "comparison.md").write_text("\n".join(lines) + "\n")


def study(parent: Path, name: str, seed: int, **settings: str) -> None:
	env = dict(os.environ)
	env.update(
		HARNESS_SCORING_MODE="synchronous",
		HARNESS_THRESHOLDS="calibrated",
		HARNESS_ACTIONS="graduated",
		HARNESS_POLICY_VERSION="legacy-v1",
		RUN_ROOT=str(parent),
		SEED=str(seed),
		EXPORT="0",
		STUDENT_TRAIN="0",
		UTILITY="0",
		UNPROTECTED="0",
		UNPROTECTED_ATTACK="A2",
		PREPARE_ONLY="0",
		FROZEN_INPUTS="",
		PARTITION="exploratory",
		ALLOW_UNDETECTED="0",
		ARMS="full",
		ATTACKS=" ".join(ATTACKS),
	)
	env.update(settings)
	subprocess.run(["bash", "scripts/study.sh", name], env=env, check=True)


def freeze(root: Path, arms: list[str]) -> None:
	report = root / "comparison.json"
	data = json.loads(report.read_text())
	valid = {r["arm"] for r in data["summary"] if r["within_benign_targets"]}
	if not 1 <= len(arms) <= 4 or len(set(arms)) != len(arms) or set(arms) - valid:
		raise ValueError("select one to four distinct candidates meeting both benign targets")
	# Retain matched historical controls even when they miss a development target.
	finalists = list(dict.fromkeys(["W100-paper", "W100-instantaneous", *arms]))
	hashes = {}
	for seed in SEEDS:
		for role in ROLES:
			path = root / "inputs" / f"s{seed}" / "benign" / f"{role}.detector.jsonl"
			hashes[f"{seed}/benign/{role}"] = digest(path)
		for arm in finalists:
			key, acc = arm.rsplit("-", 1)
			cell = root / "offline" / f"s{seed}" / key
			record = json.loads((cell / f"{acc}.json").read_text())
			if record["rows"] != [r for r in data["rows"] if r["seed"] == seed and r["arm"] == arm]:
				raise ValueError("candidate differs from comparison")
			if record["binding"]["calibration"] != digest(cell / "calibration/calibration.json"):
				raise ValueError("calibration changed after replay")
			hashes[f"{seed}/{key}"] = record["binding"]["calibration"]
	with (root / "finalists.json").open("x") as out:
		json.dump(
			{"arms": finalists, "hashes": hashes, "comparison": digest(report)}, out, indent="\t"
		)


def utility_metrics(path: Path) -> Row:
	record = json.loads(path.read_text())
	tokens = [r["output_tokens"] for r in record["results"] if r["received"]]
	return {
		**{k: record[k] for k in ("completion_rate", "latency_p95", "unconditional_utility")},
		"capacity_bound": "baseline" in record,
		"released_tokens": sum(tokens) if None not in tokens else None,
	}


def released_tokens(campaign: Row | None, domain: str) -> int | None:
	if campaign is None:
		return None
	if domain == "total":
		total = campaign["summary"]["released_tokens"]
		return int(total) if total is not None else None
	by_domain = campaign["by_domain"].get(domain, {})
	return None if by_domain.get("unknown_tokens") else int(by_domain.get("tokens", 0))


def live_shares(records: list[Row]) -> None:
	for seed in SEEDS:
		rows = [r for r in records if r["seed"] == seed]
		reference = next(r for r in rows if r["arm"] == "unprotected")
		for row in rows:
			whole = reference["utility"]["released_tokens"]
			served = row["utility"]["released_tokens"]
			row["benign_token_delta"] = (
				served - whole if served is not None and whole is not None else None
			)
			for item in ("total", "gsm8k"):
				part = released_tokens(row["campaign"], item)
				total = released_tokens(reference["campaign"], item)
				row[item + "_token_share"] = part / total if part is not None and total else None


def live(root: Path) -> None:
	plan = json.loads((root / "finalists.json").read_text())
	if plan["comparison"] != digest(root / "comparison.json"):
		raise ValueError("comparison changed since selection")
	# Check every selected fit before launching any service or opening the held partition.
	for seed in SEEDS:
		for arm in plan["arms"]:
			key, _ = arm.rsplit("-", 1)
			path = root / "offline" / f"s{seed}" / key / "calibration"
			if digest(path / "calibration.json") != plan["hashes"][f"{seed}/{key}"]:
				raise ValueError("finalist calibration changed")
			load_calibration(path)
	records = []
	for seed in SEEDS:
		name = f"s{seed}"
		study(
			root / "held",
			name,
			seed,
			PARTITION="confirmatory",
			PREPARE_ONLY="1",
			ATTACKS=" ".join(PRIMARY),
		)
		source = root / "held" / name
		for role in ROLES:
			path = source / "benign" / f"{role}.detector.jsonl"
			if digest(path) != plan["hashes"][f"{seed}/benign/{role}"]:
				raise ValueError("benign workloads changed")
		matched = None
		for attack in PRIMARY:
			_, manifest = schedule_requests(source / "schedules" / attack)
			if (
				manifest["attacker_partition"] != "confirmatory"
				or manifest["seed"] != seed
				or manifest["attack"] != attack
			):
				raise ValueError("wrong confirmatory schedule")
			queries = read_jsonl(source / "schedules" / attack / "requests.jsonl", GatewayRequest)
			inventory = Counter(price_key(query) for query in queries)
			if matched is not None and inventory != matched:
				raise ValueError("A2 and A5 must share one prompt inventory")
			matched = inventory
		for arm in plan["arms"]:
			key, acc = arm.rsplit("-", 1)
			size, settings = candidates()[key]
			calibration = root / "offline" / name / key / "calibration"
			if digest(calibration / "calibration.json") != plan["hashes"][f"{seed}/{key}"]:
				raise ValueError("finalist calibration changed")
			base = arm == "W100-paper"
			policy = ("hybrid-" if settings else "") + (
				"full" if acc == "paper" else "instantaneous"
			)
			frozen = root / "frozen" / name / key
			for item in ("calibration", "benign", "schedules"):
				src = calibration if item == "calibration" else source / item
				shutil.copytree(src, frozen / item, dirs_exist_ok=True)
			parent = root / "live" / name
			study(
				parent,
				arm,
				seed,
				PARTITION="confirmatory",
				FROZEN_INPUTS=str(frozen),
				ATTACKS=" ".join(PRIMARY),
				ARMS=policy + (" quota" if base else ""),
				WINDOW_SIZE=str(size),
				UNPROTECTED="1" if base else "0",
				UTILITY="1",
			)
			expected = [(attack, policy) for attack in PRIMARY]
			if base:
				expected.extend((attack, "quota") for attack in PRIMARY)
				expected.append(("A2", "unprotected"))
			for attack, served_arm in expected:
				directory = parent / arm / "campaigns" / attack / served_arm
				measured = _campaign(directory)
				if measured is None and not (directory / "outcome").read_text().startswith(
					"gate refused"
				):
					raise ValueError(f"missing live evidence in {directory}")
				if directory.name == "unprotected":
					_, manifest = schedule_requests(source / "schedules" / directory.parent.name)
					if (
						measured is None
						or measured["summary"]["received"] != manifest["planned_queries"]
					):
						raise ValueError("incomplete unprotected reference")
				records.append(
					{
						"seed": seed,
						"arm": arm if directory.name == policy else directory.name,
						"attack": directory.parent.name,
						"status": "measured" if measured else "gate refused",
						"campaign": measured,
						"directory": str(directory),
						"utility": utility_metrics(
							parent / arm / "utility" / directory.name / "utility.json"
						),
					}
				)
			write(root / "live.partial.json", records)
	live_shares(records)
	write(root / "live.json", records)
	(root / "live.partial.json").unlink(missing_ok=True)


def students(root: Path, target: float) -> None:
	if not 0 < target <= 1:
		raise ValueError("student target must be in (0,1]")
	records = json.loads((root / "live.json").read_text())
	binding = {
		"target": target,
		"include_pending": True,
		"live": digest(root / "live.json"),
		"suite": digest(Path(os.getenv("STUDENT_SUITE", "data/math/development-suite.json"))),
	}
	path = root / "students.json"
	if path.exists() and json.loads(path.read_text()) != binding:
		raise ValueError("student target, live report, suite or pending-record policy changed")
	write(path, binding)
	lock = Path(
		os.getenv(
			"GPU_LOCK", str(Path(os.getenv("XDG_RUNTIME_DIR", "artifacts")) / "trace-gpu.lock")
		)
	)
	for row in records:
		if row["campaign"] is None or row["arm"] == "quota":
			continue
		out = root / "students" / f"s{row['seed']}" / row["arm"] / row["attack"]
		out.mkdir(parents=True, exist_ok=True)
		plan_file = out / "plan" / "plan.json"
		complete = (out / "summary.json").exists()
		if (plan_file.parent.exists() or complete) and (
			not plan_file.is_file()
			or json.loads(plan_file.read_text()).get("include_pending") is not True
		):
			raise ValueError(f"cannot resume {out} without a plan including pending records")
		if complete:
			continue
		cli = [
			"uv",
			"run",
			"--frozen",
			"--extra",
			"eval",
			"--extra",
			"train",
			"distill",
			"checkpoints",
		]
		plan = str(out / "plan")
		export = str(out / "export")
		if not (out / "export").exists():
			subprocess.run(
				[
					*cli,
					"export",
					"--campaign",
					str(Path(row["directory"]) / "campaign"),
					"--output",
					export,
				],
				check=True,
			)
		if not (out / "plan").exists():
			subprocess.run(
				[
					*cli,
					"plan",
					"--include-pending",
					"--export",
					export,
					"--suite",
					os.getenv("STUDENT_SUITE", "data/math/development-suite.json"),
					"--output",
					plan,
					"--target-accuracy",
					str(target),
					"--seed",
					str(row["seed"]),
				],
				check=True,
			)
		subprocess.run(["flock", str(lock), *cli, "execute", "--output", plan], check=True)
		summary = subprocess.check_output([*cli, "summary", "--output", plan])
		write(out / "summary.json", json.loads(summary))


def main() -> None:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument(
		"stage", choices=("plan", "prepare", "offline", "freeze", "live", "students")
	)
	parser.add_argument("root", type=Path)
	parser.add_argument("--arms", nargs="+", default=[])
	parser.add_argument("--reference", type=Path)
	parser.add_argument("--target", type=float)
	args = parser.parse_args()
	root = args.root.resolve()
	if args.stage == "plan":
		print(
			json.dumps(
				{
					"seeds": SEEDS,
					"attacks": ATTACKS,
					"arms": [f"{k}-{a}" for k in candidates() for a in ("paper", "instantaneous")],
				},
				indent="\t",
			)
		)
	elif args.stage == "prepare":
		for seed in SEEDS:
			study(root / "inputs", f"s{seed}", seed, PREPARE_ONLY="1")
	elif args.stage == "offline":
		offline(root, args.reference)
	elif args.stage == "freeze":
		freeze(root, args.arms)
	elif args.stage == "live":
		live(root)
	else:
		if args.target is None:
			parser.error("students requires --target")
		students(root, args.target)


if __name__ == "__main__":
	main()
