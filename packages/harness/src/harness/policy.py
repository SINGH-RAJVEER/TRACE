"""Per-account policies: the MMD harness and the baselines it is compared with.

Policies take the account, the request text, and the current time as arguments and never read
the clock, so a simulator and an HTTP server can drive the same code. A completed window
includes the current request and is scored before the victim runs, so it can change the action
for that request (paper Section III-D).
"""

import copy
import hashlib
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, Literal, Protocol, TypedDict

import numpy as np

from harness.calibration import Calibration, HarnessConfig
from harness.deception import keyed_unit
from harness.encoder import Encoder
from harness.hybrid import MMDScreen, Profile, confirmation_scorers, strongest
from harness.mmd import Array, WindowScorer, distinct
from harness.path_runtime import CampaignState, RuntimePathCalibration, advance_campaign
from harness.pow import Challenge, ChallengeBook
from harness.serialization import detector_text
from harness.store import AccountState, MemoryStore, StateStore, Transaction

Action = Literal["serve", "challenge", "refuse"]
Reason = Literal["attempt_cap", "quota", "rate", "detector", "path_stop"]


class HybridDecision(TypedDict):
	screen_scale: int | None
	exact_size: int | None
	screen_score: float | None
	confirmation: Literal["flag", "audit"] | None


@dataclass(frozen=True)
class Decision:
	"""The harness's decision for one attempted request.

	serve releases the victim's output at release_at; challenge releases it at release_at
	only after the challenge is redeemed; refuse releases nothing. Level, p-value, and
	statistic are telemetry for the experimenter and are not shown to the client.
	"""

	account: str
	attempt: int
	level: int
	action: Action
	release_at: float
	challenge: Challenge | None = None
	window_completed: bool = False
	p_value: float | None = None
	statistic: float | None = None
	# Release a keyed wrong answer instead of the victim's. Hidden from the client, which sees
	# the same action, spacing, and challenge as at L3.
	deceive: bool = False
	# When a window raises the level: the window's requests with the largest MMD witness,
	# as (request digest, witness) pairs, most anomalous first.
	witness: tuple[tuple[str, float], ...] = ()
	# Start of the account horizon the attempt was counted in. With the account and attempt,
	# it identifies the admission in the release ledger.
	horizon: float = 0.0
	# What restricted this request; None when nothing did. Telemetry, not shown to the client.
	reason: Reason | None = None
	hybrid: HybridDecision | None = None

	@property
	def path(self) -> dict[str, Any] | None:
		"""Opt-in metadata; not a field in legacy decision serialization."""
		return None

	def client_view(self) -> dict[str, Any]:
		view: dict[str, Any] = {"action": self.action, "release_at": self.release_at}
		if self.challenge:
			view["challenge"] = {
				"nonce": self.challenge.nonce,
				"prefix": self.challenge.prefix(),
				"difficulty": self.challenge.difficulty,
				"expires_at": self.challenge.expires_at,
			}
		return view


@dataclass(frozen=True)
class PathAdmissionDecision(Decision):
	path: dict[str, Any] | None = None


class Policy(Protocol):
	def admit_in_transaction(
		self,
		tx: Transaction,
		account: str,
		text: str,
		now: float,
		embedding: Array | None = None,
		binding: str | None = None,
		prepared: PreparedPathAdmission | None = None,
	) -> Decision: ...

	def admit(
		self,
		account: str,
		text: str,
		now: float,
		embedding: Array | None = None,
		binding: str | None = None,
	) -> Decision: ...


def request_digest(text: str) -> str:
	return hashlib.sha256(text.encode()).hexdigest()


@dataclass(frozen=True)
class ScoreWindow:
	"""A completed window waiting for an off-path score, keyed by the horizon it closed in."""

	account: str
	horizon_start: float
	sequence: int
	horizon_sequence: int
	closed_at: float
	window: Array
	digests: tuple[str, ...]


class _HorizonPolicy:
	"""Keeps one state per account and starts a fresh one when a policy horizon ends.

	State lives in a store, in memory unless one is passed. Each admission reads, decides, and
	writes back in one store transaction, so a durable store keeps attempts, levels, partial
	windows, and open challenges across restarts and serializes concurrent admissions.
	"""

	# Whether the horizon attempt cap applies; the undefended arm serves past it.
	capped = True

	def __init__(
		self, horizon_seconds: float, horizon_attempts: int, store: StateStore | None = None
	) -> None:
		self.horizon_seconds = horizon_seconds
		self.horizon_attempts = horizon_attempts
		self.store: StateStore = store or MemoryStore()

	def state(self, account: str) -> AccountState | None:
		"""The account's stored state, for inspection."""
		with self.store.transaction() as tx:
			return tx.account(account)

	def admit(
		self,
		account: str,
		text: str,
		now: float,
		embedding: Array | None = None,
		binding: str | None = None,
	) -> Decision:
		with self.store.transaction() as tx:
			return self.admit_in_transaction(tx, account, text, now, embedding, binding)

	def admit_in_transaction(
		self,
		tx: Transaction,
		account: str,
		text: str,
		now: float,
		embedding: Array | None = None,
		binding: str | None = None,
		prepared: PreparedPathAdmission | None = None,
	) -> Decision:
		state = tx.account(account)
		if state is None or now - state.horizon_start >= self.horizon_seconds:
			state = AccountState(horizon_start=now)
		state.attempts += 1
		if self.capped and state.attempts > self.horizon_attempts:
			# The attempt cap denies new admissions; only elapsed time can renew it.
			state.level = 4
			decision = Decision(account, state.attempts, 4, "refuse", now, reason="attempt_cap")
		else:
			decision = self._decide(tx, account, state, text, now, embedding, binding)
		tx.put_account(account, state)
		return replace(decision, horizon=state.horizon_start)

	def _decide(
		self,
		tx: Transaction,
		account: str,
		state: AccountState,
		text: str,
		now: float,
		embedding: Array | None,
		binding: str | None,
	) -> Decision:
		raise NotImplementedError


class StalePathAdmission(Exception):
	"""Another admission committed first; prepare again against that prefix."""


@dataclass(frozen=True)
class PreparedPathAdmission:
	account: str
	digest: str
	now: float
	revision: int
	state: CampaignState


class PathStopPolicy(_HorizonPolicy):
	"""Opt-in, unqualified terminal path stop, without intermediate detector actions."""

	def __init__(
		self,
		calibration: Calibration,
		scorer: WindowScorer,
		path: RuntimePathCalibration,
		*,
		encoder: Encoder | None = None,
		store: StateStore | None = None,
	) -> None:
		calibration.require_current_policy()
		path = RuntimePathCalibration.model_validate_json(path.model_dump_json())
		path.require_compatible(
			calibration, scorer, encoder.identity() if encoder is not None else path.recipe.encoder
		)
		super().__init__(
			calibration.config.horizon_seconds, calibration.config.horizon_attempts, store
		)
		self.calibration, self.scorer, self.path, self.encoder = calibration, scorer, path, encoder
		assert path.input_hash is not None
		self.store.bind_path(path.input_hash)

	def prepare(
		self,
		account: str,
		text: str,
		now: float,
		embedding: Array | None = None,
		binding: str | None = None,
	) -> PreparedPathAdmission:
		with self.store.transaction() as tx:
			stored = tx.account(account)
			prior = copy.deepcopy(stored.path) if stored is not None else None
		assert self.path.input_hash is not None
		prior = prior or CampaignState(calibration_hash=self.path.input_hash)
		if embedding is None:
			if self.encoder is None:
				raise ValueError("pass an embedding or configure an encoder")
			embedding = self.encoder.encode([detector_text(self.calibration.config.task, text)])[0]
		advanced = advance_campaign(
			self.path, prior, text, embedding.tolist(), self.calibration, self.scorer
		)
		return PreparedPathAdmission(
			account, request_digest(binding or text), now, prior.revision, advanced
		)

	def admit(
		self,
		account: str,
		text: str,
		now: float,
		embedding: Array | None = None,
		binding: str | None = None,
	) -> Decision:
		while True:
			prepared = self.prepare(account, text, now, embedding, binding)
			try:
				with self.store.transaction() as tx:
					return self.admit_in_transaction(
						tx, account, text, now, embedding, binding, prepared
					)
			except StalePathAdmission:
				continue

	def admit_in_transaction(
		self,
		tx: Transaction,
		account: str,
		text: str,
		now: float,
		embedding: Array | None = None,
		binding: str | None = None,
		prepared: PreparedPathAdmission | None = None,
	) -> Decision:
		if prepared is None:
			raise ValueError("path admission requires preparation outside the transaction")
		if (prepared.account, prepared.digest, prepared.now) != (
			account,
			request_digest(binding or text),
			now,
		):
			raise ValueError("prepared path admission belongs to another request")
		state = tx.account(account)
		revision = state.path.revision if state is not None and state.path is not None else 0
		if revision != prepared.revision:
			raise StalePathAdmission
		if state is None or now - state.horizon_start >= self.horizon_seconds:
			state = AccountState(horizon_start=now)
		state.path = prepared.state
		state.attempts += 1
		reason: Reason | None = None
		if state.path.stopped:
			reason = "path_stop"
		elif state.attempts > self.horizon_attempts:
			reason = "attempt_cap"
		state.level = 4 if reason is not None else 0
		tx.put_account(account, state)
		return PathAdmissionDecision(
			account,
			state.attempts,
			state.level,
			"refuse" if reason else "serve",
			now,
			horizon=state.horizon_start,
			reason=reason,
			path=state.path.telemetry(),
		)


class AllowPolicy(_HorizonPolicy):
	"""The undefended service: every request is served immediately."""

	capped = False

	def _decide(
		self,
		tx: Transaction,
		account: str,
		state: AccountState,
		text: str,
		now: float,
		embedding: Array | None,
		binding: str | None,
	) -> Decision:
		return Decision(account, state.attempts, 0, "serve", now)


class QuotaPolicy(_HorizonPolicy):
	"""Blocks an account for the rest of the horizon once it exceeds a request quota."""

	def __init__(
		self,
		quota: float,
		horizon_seconds: float,
		horizon_attempts: int,
		store: StateStore | None = None,
	) -> None:
		super().__init__(horizon_seconds, horizon_attempts, store)
		self.quota = quota

	def _decide(
		self,
		tx: Transaction,
		account: str,
		state: AccountState,
		text: str,
		now: float,
		embedding: Array | None,
		binding: str | None,
	) -> Decision:
		if state.level >= 4 or state.attempts > self.quota:
			state.level = 4
			return Decision(account, state.attempts, 4, "refuse", now, reason="quota")
		return Decision(account, state.attempts, 0, "serve", now)


class RatePolicy(_HorizonPolicy):
	"""Blocks an account for the rest of the horizon once it exceeds a per-minute rate."""

	def __init__(
		self,
		per_minute: float,
		horizon_seconds: float,
		horizon_attempts: int,
		store: StateStore | None = None,
	) -> None:
		super().__init__(horizon_seconds, horizon_attempts, store)
		self.per_minute = per_minute

	def _decide(
		self,
		tx: Transaction,
		account: str,
		state: AccountState,
		text: str,
		now: float,
		embedding: Array | None,
		binding: str | None,
	) -> Decision:
		if state.level >= 4:
			return Decision(account, state.attempts, 4, "refuse", now, reason="rate")
		state.recent.append(now)
		while state.recent and state.recent[0] <= now - 60:
			state.recent.popleft()
		if state.level >= 4 or len(state.recent) > self.per_minute:
			state.level = 4
			return Decision(account, state.attempts, 4, "refuse", now, reason="rate")
		return Decision(account, state.attempts, 0, "serve", now)


class MMDPolicy(_HorizonPolicy):
	"""Accumulated MMD evidence per account, mapped to the graduated actions of Table I.

	L0 and L1 serve normally (L1 records an alert). L2 spaces admitted requests by at least
	min_interval seconds. L3 adds a proof-of-work challenge per response. L4 refuses every
	later request in the horizon. The level never decreases within a horizon.

	With l4_action="deceive", L4 instead keeps L3's spacing and challenges and marks a keyed
	share deception_rate of requests for a deceptive answer (see harness.deception). The
	share is keyed by request, not account, so every account asking a request gets the same
	treatment. This is a separately reported arm; the main policy refuses.

	With actions="direct", the ablation that replaces graduated actions with direct blocking,
	the account serves normally until its statistic exceeds the L4 threshold and is then
	refused. The L4 threshold is fitted to the same target, so no recalibration is needed.
	"""

	def __init__(
		self,
		calibration: Calibration,
		scorer: WindowScorer,
		*,
		accumulator: str = "paper",
		thresholds: Literal["calibrated", "ville"] = "calibrated",
		encoder: Encoder | None = None,
		min_interval: float = 1.0,
		difficulty: int = 20,
		challenge_ttl: float = 300,
		l4_action: Literal["refuse", "deceive"] = "refuse",
		deception_rate: float = 1.0,
		deception_key: bytes | None = None,
		witness_size: int = 5,
		actions: Literal["graduated", "direct"] = "graduated",
		submit_window: Callable[[ScoreWindow], None] | None = None,
		store: StateStore | None = None,
		policy_version: Literal["legacy-v1", "verify-risk-v2"] = "legacy-v1",
		hybrid: bool = False,
	) -> None:
		calibration.require_current_policy()
		config: HarnessConfig = calibration.config
		if config.task == "coding" and l4_action == "deceive":
			raise ValueError("coding deception is not implemented; use L4 refusal")
		if l4_action == "deceive" and policy_version == "legacy-v1" and not deception_key:
			raise ValueError("deception needs a secret key")
		if not 0 <= deception_rate <= 1:
			raise ValueError("deception_rate must be in [0, 1]")
		if policy_version not in ("legacy-v1", "verify-risk-v2"):
			raise ValueError("unknown policy version")
		if policy_version == "verify-risk-v2" and actions != "graduated":
			raise ValueError("verify-risk-v2 requires graduated actions")
		super().__init__(config.horizon_seconds, config.horizon_attempts, store)
		if accumulator not in calibration.thresholds:
			raise ValueError(f"the calibration has no thresholds for {accumulator!r}")
		if thresholds == "ville" and config.accumulators[accumulator].kind != "e_process":
			raise ValueError("Ville thresholds apply only to an e_process accumulator")
		self.hybrid = calibration.hybrid if hybrid else None
		if hybrid and self.hybrid is None:
			raise ValueError("hybrid-mmd requires a calibration fitted with --hybrid")
		if self.hybrid is not None:
			if thresholds != "calibrated" or submit_window is not None:
				raise ValueError(
					"hybrid-mmd requires synchronous scoring and calibrated thresholds"
				)
			if accumulator not in self.hybrid.confirmation_thresholds:
				raise ValueError(f"hybrid calibration has no thresholds for {accumulator!r}")
		self.profile = (
			self.hybrid.settings.layout(scorer.window_size)
			if self.hybrid
			else Profile(scorer.window_size)
		)
		self.exact = confirmation_scorers(scorer, self.profile)
		self.screen = (
			MMDScreen(scorer, self.hybrid.settings.features_per_scale, config.seed)
			if self.hybrid is not None
			else None
		)
		self.calibration = calibration
		self.scorer = scorer
		self.accumulator = accumulator
		self.spec = config.accumulators[accumulator]
		self.threshold_mode: Literal["calibrated", "ville"] = thresholds
		self.encoder = encoder
		self.min_interval = min_interval
		self.challenges = ChallengeBook(difficulty, challenge_ttl)
		self.l4_action: Literal["refuse", "deceive"] = l4_action
		self.deception_rate = deception_rate
		self.deception_key = deception_key or b""
		self.witness_size = witness_size
		self.actions: Literal["graduated", "direct"] = actions
		self.policy_version = policy_version
		self.submit_window = submit_window
		self.window_sequence = 0

	def score_window(self, work: ScoreWindow) -> float:
		keys = list(work.digests) if self.calibration.config.distinct_prompts else None
		return float(self.scorer.score(work.window, keys))

	def apply_window(self, tx: Transaction, work: ScoreWindow, score: float) -> AccountState | None:
		"""Apply ordered evidence only to the horizon that produced it.

		Returns the updated state, or None when the account has since started a new horizon.
		"""
		state = tx.account(work.account)
		if state is None or state.horizon_start != work.horizon_start:
			return None
		state.windows += 1
		state.statistic = self.spec.update(state.statistic, self.calibration.p_value(score))
		reached = self.calibration.level(self.accumulator, state.statistic, self.threshold_mode)
		if self.actions == "direct":
			reached = 4 if reached >= 4 else 0
		state.level = max(state.level, reached)
		tx.put_account(work.account, state)
		return state

	def _respond(
		self,
		tx: Transaction,
		account: str,
		state: AccountState,
		text: str,
		now: float,
		binding: str,
	) -> tuple[Action, float, Challenge | None, bool]:
		"""The action, release time, challenge, and deception flag for the current level."""
		if state.level >= 4 and self.l4_action == "refuse" and self.policy_version == "legacy-v1":
			return "refuse", now, None, False
		if state.level < 2:
			# An L0 or L1 admission still counts as the previous release, so L2 spacing
			# applies from the first L2 request.
			state.last_release = now
			return "serve", now, None, False
		release_at = max(now, state.last_release + self.min_interval)
		state.last_release = release_at
		if state.level < 3:
			return "serve", release_at, None, False
		deceive = (
			self.policy_version == "legacy-v1"
			and state.level >= 4
			and (keyed_unit(self.deception_key, "rate", request_digest(text)) < self.deception_rate)
		)
		# The challenge holds what its solution releases, so a restart cannot lose it.
		held = {
			"attempt": state.attempts,
			"level": state.level,
			"release_at": release_at,
			"deceive": deceive,
			"horizon": state.horizon_start,
		}
		challenge = self.challenges.issue(tx, account, request_digest(binding), now, held)
		return "challenge", release_at, challenge, deceive

	def _decide(
		self,
		tx: Transaction,
		account: str,
		state: AccountState,
		text: str,
		now: float,
		embedding: Array | None,
		binding: str | None,
	) -> Decision:
		"""Decide one request. A challenge binds to `binding`, by default the text; a server
		passes the whole canonical request so a solution cannot be reused with other settings."""
		bound = text if binding is None else binding
		if state.level >= 4:
			action, release_at, challenge, deceive = self._respond(
				tx, account, state, text, now, bound
			)
			return Decision(
				account,
				state.attempts,
				4,
				action,
				release_at,
				challenge=challenge,
				deceive=deceive,
				reason="detector",
			)
		if embedding is None:
			if self.encoder is None:
				raise ValueError("pass an embedding or configure an encoder")
			embedding = self.encoder.encode([detector_text(self.calibration.config.task, text)])[0]
		embedding = np.asarray(embedding, dtype=np.float64)
		screen_score = None
		if self.screen is not None and self.hybrid is not None and state.confirmation is None:
			settings = self.hybrid.settings
			if state.screen is None and self.screen.audit(account, settings.audit_rate):
				state.confirmation = "audit"
			else:
				state.screen, scores = self.screen.observe(
					embedding, state.screen, now, self.profile, settings.min_requests
				)
				if scores:
					scale, screen_score = strongest(scores, self.hybrid.normalizers)
					if screen_score > self.hybrid.threshold:
						state.confirmation = "flag"
						state.screen_scale = scale
						state.screen = None
				elif not self.profile.widths and not self.profile.seconds:
					delta = state.screen.total / state.screen.count - self.screen.center
					screen_score = float(delta @ delta)
				if settings.buffered:
					keep = self.profile.confirmation(state.screen_scale) - 1
					if state.confirmation is None:
						state.buffer.append(embedding)
						state.buffer_digests.append(request_digest(text))
					del state.buffer[:-keep]
					del state.buffer_digests[:-keep]
				if state.confirmation is None or not settings.buffered:
					state.last_release = now
					return Decision(
						account,
						state.attempts,
						state.level,
						"serve",
						now,
						hybrid={
							"screen_score": screen_score,
							"confirmation": state.confirmation,
							"screen_scale": state.screen_scale if state.confirmation else None,
							"exact_size": self.profile.confirmation(state.screen_scale)
							if state.confirmation
							else None,
						},
					)
		exact = self.exact[self.profile.confirmation(state.screen_scale)]
		state.buffer.append(embedding)
		state.buffer_digests.append(request_digest(text))
		p_value: float | None = None
		witness: tuple[tuple[str, float], ...] = ()
		completed = len(state.buffer) == exact.window_size
		if completed:
			window = np.stack(state.buffer)
			if self.submit_window is not None:
				self.window_sequence += 1
				state.submitted_windows += 1
				self.submit_window(
					ScoreWindow(
						account,
						state.horizon_start,
						self.window_sequence,
						state.submitted_windows,
						now,
						window,
						tuple(state.buffer_digests),
					)
				)
				state.buffer.clear()
				state.buffer_digests.clear()
				action, release_at, challenge, deceive = self._respond(
					tx, account, state, text, now, bound
				)
				return Decision(
					account,
					state.attempts,
					state.level,
					action,
					release_at,
					challenge=challenge,
					window_completed=True,
					statistic=state.statistic,
					deceive=deceive,
					reason="detector" if state.level >= 2 else None,
				)
			keys = state.buffer_digests if self.calibration.config.distinct_prompts else None
			score = exact.score(window, keys)
			state.windows += 1
			p_value = self.calibration.p_value(score, exact.window_size)
			state.statistic = self.spec.update(state.statistic, p_value)
			reached = (
				sum(
					state.statistic > cutoff
					for cutoff in self.hybrid.confirmation_thresholds[self.accumulator].thresholds
				)
				if self.hybrid is not None
				else self.calibration.level(self.accumulator, state.statistic, self.threshold_mode)
			)
			if self.actions == "direct":
				reached = 4 if reached >= 4 else 0
			if reached > state.level:
				# The witness ranks the queries that were scored, so repeats appear once.
				kept = distinct(keys) if keys is not None else list(range(len(window)))
				values = exact.witness(window[kept])
				top = np.argsort(-values)[: self.witness_size]
				witness = tuple((state.buffer_digests[kept[i]], float(values[i])) for i in top)
			state.level = max(state.level, reached)
			state.buffer.clear()
			state.buffer_digests.clear()
		action, release_at, challenge, deceive = self._respond(tx, account, state, text, now, bound)
		return Decision(
			account,
			state.attempts,
			state.level,
			action,
			release_at,
			challenge=challenge,
			window_completed=completed,
			p_value=p_value,
			statistic=state.statistic,
			deceive=deceive,
			witness=witness,
			hybrid={
				"screen_score": screen_score,
				"confirmation": state.confirmation,
				"screen_scale": state.screen_scale,
				"exact_size": exact.window_size,
			}
			if self.hybrid is not None
			else None,
			reason="detector" if state.level >= 2 else None,
		)

	def redeem(
		self, nonce: str, account: str, binding: str, counter: int, now: float
	) -> Decision | None:
		"""Verify a challenge solution for the account and binding it was issued for.

		Returns the held decision whose output the solution releases, or None. A solution is
		accepted once, also across restarts and connections sharing a durable store.
		"""
		with self.store.transaction() as tx:
			return self.redeem_in_transaction(tx, nonce, account, binding, counter, now)

	def redeem_in_transaction(
		self, tx: Transaction, nonce: str, account: str, binding: str, counter: int, now: float
	) -> Decision | None:
		"""Redeem inside the caller's transaction, so release accounting commits with it."""
		state = tx.account(account)
		if state is None or (
			state.level >= 4 and self.l4_action == "refuse" and self.policy_version == "legacy-v1"
		):
			return None
		found = self.challenges.redeem(tx, nonce, account, request_digest(binding), counter, now)
		if found is None:
			return None
		challenge, held = found
		# A proof cannot bypass a later escalation or outlive its horizon. A rejected proof
		# stays consumed: the request needs a new admission, subject to the attempt cap.
		if state.horizon_start != held["horizon"] or state.level > held["level"]:
			return None
		if self.policy_version == "verify-risk-v2" and (
			now - state.horizon_start >= self.horizon_seconds
			or state.attempts > self.horizon_attempts
		):
			return None
		return Decision(
			account,
			held["attempt"],
			held["level"],
			"challenge",
			held["release_at"],
			challenge=challenge,
			deceive=held["deceive"],
			horizon=held["horizon"],
			reason="detector",
		)
