"""Streaming random Fourier feature approximation to the mixed RBF kernel."""

import hashlib
from dataclasses import dataclass, field

import numpy as np

from harness.mmd import Array, WindowScorer


@dataclass
class ScreenState:
	total: Array
	count: int = 0
	history: list[tuple[float, Array]] = field(default_factory=list)


@dataclass(frozen=True)
class Profile:
	exact: int
	widths: tuple[int, ...] = ()
	stride: int = 1
	seconds: int = 0

	def confirmation(self, scale: int) -> int:
		return min(scale, self.exact) if len(self.widths) > 1 and scale else self.exact


PROFILES = {
	"H1": Profile(10),
	"H2": Profile(25),
	"H3": Profile(50),
	"H4": Profile(20, (20,), 5),
	"H5": Profile(25, (50,), 10),
	"H6": Profile(50, (10, 25, 50, 100)),
	"S20": Profile(20, (20,)),
	"T5": Profile(25, seconds=300),
	"T60": Profile(25, seconds=3600),
	"T1440": Profile(25, seconds=86400),
}


def confirmation_scorers(scorer: WindowScorer, profile: Profile) -> dict[int, WindowScorer]:
	if scorer.window_size != profile.exact:
		raise ValueError(f"hybrid profile requires window size {profile.exact}")
	sizes = {profile.confirmation(width) for width in profile.widths}
	return {
		size: scorer
		if size == profile.exact
		else WindowScorer(scorer.references[:, :size], scorer.sigma, scorer.scales)
		for size in sizes | {profile.exact}
	}


class MMDScreen:
	"""Approximate squared distance to the pooled reference mean in feature space."""

	def __init__(self, scorer: WindowScorer, features_per_scale: int, seed: int) -> None:
		rng = np.random.default_rng(seed)
		dimension = scorer.references.shape[-1]
		count = features_per_scale * len(scorer.scales)
		self.frequencies = rng.standard_normal((dimension, count))
		self.frequencies /= np.repeat(np.asarray(scorer.scales) * scorer.sigma, features_per_scale)
		self.phases = rng.uniform(0, 2 * np.pi, count)
		self.normalization = np.sqrt(2.0 / count)
		references = scorer.references.reshape(-1, dimension)
		# Bound the temporary projection matrix independently of the reference count.
		self.center = sum(
			(
				self.features(references[i : i + 256]).sum(axis=0)
				for i in range(0, len(references), 256)
			),
			start=np.zeros(count),
		) / len(references)
		self.seed = seed

	def features(self, embedding: Array) -> Array:
		return np.asarray(
			np.cos(embedding @ self.frequencies + self.phases) * self.normalization,
			dtype=np.float64,
		)

	def observe(
		self,
		embedding: Array,
		state: ScreenState | None,
		now: float,
		profile: Profile,
		minimum: int,
	) -> tuple[ScreenState, dict[int, float]]:
		"""Return eligible squared distances. Scale zero denotes prefix or elapsed time."""
		feature = self.features(embedding)
		if state is None:
			state = ScreenState(np.zeros_like(feature))
		state.count += 1

		def distance(mean: Array) -> float:
			delta = mean - self.center
			return float(delta @ delta)

		if profile.widths:
			state.history.append((now, feature))
			if len(state.history) > max(profile.widths):
				state.history.pop(0)
			return state, {
				width: distance(np.mean([x for _, x in state.history[-width:]], axis=0))
				for width in profile.widths
				if state.count >= max(width, minimum)
				and (state.count - width) % profile.stride == 0
			}
		state.total = state.total + feature
		count = state.count
		if profile.seconds:
			state.history.append((now, feature))
			while state.history[0][0] <= now - profile.seconds:
				state.total -= state.history.pop(0)[1]
			count = len(state.history)
		score = distance(state.total / count)
		return state, {0: score} if count >= minimum else {}

	def audit(self, account: str, rate: float) -> bool:
		digest = hashlib.sha256(f"hybrid-mmd-v1:{self.seed}:{account}".encode()).digest()
		return int.from_bytes(digest[:8], "big") < int(rate * 2**64)


def strongest(scores: dict[int, float], normalizers: dict[int, float]) -> tuple[int, float]:
	return max(
		((width, score / normalizers.get(width, 1.0)) for width, score in scores.items()),
		key=lambda pair: pair[1],
	)
