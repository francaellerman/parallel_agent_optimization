"""Small models for output length, human time, and inference time.

The defaults are starting estimates. Load fitted values for experiments.
observe_review expects active review time; SWE-chat only supplies elapsed
response windows. The models keep counts and timings, not chat text."""

from dataclasses import asdict, dataclass, field
import math


def positive(value, name, allow_zero=False):
    if not math.isfinite(value) or value < 0 or (not allow_zero and value == 0):
        raise ValueError(f"{name} must be finite and {'nonnegative' if allow_zero else 'positive'}")


@dataclass(frozen=True)
class Metadata:
    prompt_tokens: int
    input_tokens: int
    response_tokens: int = 0
    turn: int = 0
    max_output_tokens: int = 1024
    cached_tokens: int = 0

    def __post_init__(self):
        for name, value in asdict(self).items():
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.max_output_tokens == 0 or self.cached_tokens > self.input_tokens:
            raise ValueError("invalid output limit or cache count")
        if self.prompt_tokens > self.input_tokens:
            raise ValueError("prompt_tokens cannot exceed the full input_tokens")
        # A visible agent block may contain several API responses. Its length
        # can exceed the per-call output limit for the next model request.

    def output_features(self):
        return (1.0, math.log1p(self.prompt_tokens / 128), math.log1p(self.turn))

    def review_features(self):
        return (1.0, math.log1p(self.response_tokens / 128), math.log1p(self.prompt_tokens / 128))


@dataclass
class LogRegression:
    """Predict log duration or log token count from three features.

    Track weights and their uncertainty. Completed observations update both.
    The update assumes Gaussian weight uncertainty and fixed Gaussian noise.
    """

    weights: list[float]
    covariance: list[list[float]] = field(default_factory=lambda: [
        [0.5, 0.0, 0.0], [0.0, 0.15, 0.0], [0.0, 0.0, 0.15]])
    noise: float = 0.65
    observations: int = 0

    def __post_init__(self):
        positive(self.noise, "noise")
        if len(self.weights) != 3 or len(self.covariance) != 3 or any(len(row) != 3 for row in self.covariance):
            raise ValueError("regression must have three coefficients")
        if not all(math.isfinite(x) for x in self.weights + sum(self.covariance, [])):
            raise ValueError("nonfinite regression coefficients")
        # Cholesky check rejects corrupt saved profiles before they affect actions.
        lower = [[0.0] * 3 for _ in range(3)]
        for i in range(3):
            for j in range(i + 1):
                if not math.isclose(self.covariance[i][j], self.covariance[j][i], abs_tol=1e-10):
                    raise ValueError("covariance must be symmetric")
                value = self.covariance[i][j] - sum(lower[i][k] * lower[j][k] for k in range(j))
                if i == j:
                    positive(value, "covariance diagonal")
                    lower[i][j] = math.sqrt(value)
                else:
                    lower[i][j] = value / lower[j][j]
        if type(self.observations) is not int or self.observations < 0:
            raise ValueError("invalid observation count")

    def predict(self, features):
        mean = sum(w * x for w, x in zip(self.weights, features))
        variance = self.noise ** 2 + sum(features[i] * self.covariance[i][j] * features[j]
                                        for i in range(3) for j in range(3))
        return mean, math.sqrt(max(variance, 1e-12))

    def mean(self, features):
        mu, sigma = self.predict(features)
        return math.exp(min(50, mu + sigma * sigma / 2))

    @staticmethod
    def _log_survival(z):
        if z < 8:
            return math.log(0.5 * math.erfc(z / math.sqrt(2)))
        return -z * z / 2 - math.log(z) - math.log(2 * math.pi) / 2 + math.log(1 - 1 / z**2 + 3 / z**4)

    def remaining_mean(self, features, elapsed):
        if elapsed <= 0:
            return self.mean(features)
        mu, sigma = self.predict(features)
        z = (math.log(elapsed) - mu) / sigma
        log_total = mu + sigma * sigma / 2 + self._log_survival(z - sigma) - self._log_survival(z)
        return max(0.0, elapsed * math.expm1(min(50, log_total - math.log(elapsed))))

    def sample(self, features, rng, elapsed=0.0):
        """Sample a total size or duration larger than the progress already observed."""
        mu, sigma = self.predict(features)
        if elapsed <= 0:
            z = rng.gauss(0, 1)
        else:
            bound = (math.log(elapsed) - mu) / sigma
            if bound <= 0:
                z = rng.gauss(0, 1)
                while z < bound:
                    z = rng.gauss(0, 1)
            else:
                # Stable normal-tail rejection sampler; no 1-CDF cancellation.
                rate = (bound + math.sqrt(bound * bound + 4)) / 2
                while True:
                    z = bound + rng.expovariate(rate)
                    if rng.random() <= math.exp(-0.5 * (z - rate) ** 2):
                        break
        return max(elapsed, math.exp(min(50, mu + sigma * z)))

    def update(self, features, value):
        positive(value, "observation")
        cov_x = [sum(row[j] * features[j] for j in range(3)) for row in self.covariance]
        denominator = self.noise ** 2 + sum(x * c for x, c in zip(features, cov_x))
        error = math.log(value) - sum(w * x for w, x in zip(self.weights, features))
        self.weights = [w + c * error / denominator for w, c in zip(self.weights, cov_x)]
        self.covariance = [[self.covariance[i][j] - cov_x[i] * cov_x[j] / denominator
                            for j in range(3)] for i in range(3)]
        self.observations += 1

    def update_censored(self, features, lower_bound):
        """Moment-matched Gaussian update for log(size) >= log(lower_bound).

        Unlike the completed-data conjugate update, this posterior approximation
        is not exact. A token-limit hit raises the size estimate without inventing
        a final response length or treating it as successful task completion.
        """
        positive(lower_bound, "censoring bound")
        mu, sigma = self.predict(features)
        z = (math.log(lower_bound) - mu) / sigma
        ratio = math.exp(-z * z / 2 - math.log(2 * math.pi) / 2 - self._log_survival(z))
        cov_x = [sum(row[j] * features[j] for j in range(3)) for row in self.covariance]
        self.weights = [w + c * ratio / sigma for w, c in zip(self.weights, cov_x)]
        reduction = min(1.0, max(0.0, ratio * (ratio - z))) / sigma**2
        self.covariance = [[self.covariance[i][j] - cov_x[i] * cov_x[j] * reduction
                            for j in range(3)] for i in range(3)]


@dataclass
class Beliefs:
    review: LogRegression = field(default_factory=lambda: LogRegression([math.log(20), 0.45, 0.1]))
    output: LogRegression = field(default_factory=lambda: LogRegression([math.log(256), 0.2, 0.0]))
    tool: LogRegression = field(default_factory=lambda: LogRegression([math.log(2), 0.0, 0.0]))
    # Beta prior for task completion after review; Dirichlet for call transitions.
    review_outcomes: list[float] = field(default_factory=lambda: [2.0, 2.0])  # done, continue
    call_outcomes: list[float] = field(default_factory=lambda: [3.0, 1.0, 0.5])  # review, tool, done
    censored_outputs: int = 0

    def __post_init__(self):
        if len(self.review_outcomes) != 2 or len(self.call_outcomes) != 3:
            raise ValueError("invalid outcome counts")
        for value in self.review_outcomes:
            positive(value, "outcome prior")
        for value in self.call_outcomes:
            positive(value, "call outcome prior", allow_zero=True)
        positive(sum(self.call_outcomes), "total call outcomes")
        if type(self.censored_outputs) is not int or self.censored_outputs < 0:
            raise ValueError("invalid censored output count")

    def observe_review(self, metadata, *, active_seconds=None, completed_task=None):
        """One completed review, including a user override; never a whole window."""
        if completed_task is not None and type(completed_task) is not bool:
            raise ValueError("completed_task must be bool or None")
        if active_seconds is not None:
            self.review.update(metadata.review_features(), active_seconds)
        if completed_task is not None:
            self.review_outcomes[0 if completed_task else 1] += 1

    def observe_response(self, metadata, *, output_tokens, finish_reason, next_phase):
        if next_phase not in ("review", "tool", "done"):
            raise ValueError("next_phase must be review, tool, or done")
        if type(output_tokens) is not int or output_tokens < 0 or output_tokens > metadata.max_output_tokens:
            raise ValueError("invalid output_tokens")
        if finish_reason == "length":
            if output_tokens == 0:
                raise ValueError("a censored output must have observed tokens")
            self.output.update_censored(metadata.output_features(), output_tokens)
            self.censored_outputs += 1
            return  # A token-limit termination is not evidence of a short successful answer.
        if finish_reason not in ("stop", "tool_calls"):
            raise ValueError("only successful or length-limited responses can be observed")
        self.output.update(metadata.output_features(), max(1, output_tokens))
        self.call_outcomes[("review", "tool", "done").index(next_phase)] += 1

    def observe_tool(self, seconds):
        self.tool.update((1.0, 0.0, 0.0), seconds)

    def to_dict(self):
        return {"schema_version": 1, **asdict(self)}

    @classmethod
    def from_dict(cls, data):
        data = dict(data)
        if data.pop("schema_version") != 1:
            raise ValueError("unsupported profile schema")
        for name in ("review", "output", "tool"):
            data[name] = LogRegression(**data[name])
        return cls(**data)


@dataclass(frozen=True)
class ServiceModel:
    """Uncalibrated, shared-server fluid approximation used ONLY for planning.

    Each iteration shares overhead across requests. Decode uses one token per
    decoding request; prefills share the remaining token budget. Prefill work
    extends the iteration and slows concurrent decode. This is not vLLM or BLIS.
    Cache hits must be supplied from known data; future hits are not invented.
    """

    shared_step_s: float = 0.008
    per_request_step_s: float = 0.003
    context_step_s_per_1k: float = 0.0003
    prefill_tokens_per_s: float = 4000.0
    max_num_batched_tokens: int = 2048

    def __post_init__(self):
        for name in ("shared_step_s", "per_request_step_s", "context_step_s_per_1k"):
            positive(getattr(self, name), name, allow_zero=True)
        positive(self.shared_step_s + self.per_request_step_s, "decode step")
        positive(self.prefill_tokens_per_s, "prefill throughput")
        if type(self.max_num_batched_tokens) is not int or self.max_num_batched_tokens < 4:
            raise ValueError("max_num_batched_tokens must be an integer >= 4")

    def step_seconds(self, contexts):
        return (self.shared_step_s + self.per_request_step_s * len(contexts)
                + self.context_step_s_per_1k * sum(contexts) / 1024)

    def rates(self, jobs):
        """jobs: (remaining_prefill, remaining_output, context); return token/s."""
        if not jobs:
            return []
        decoding = sum(prefill <= 1e-8 for prefill, _, _ in jobs)
        budget = self.max_num_batched_tokens - decoding
        allocation = [0.0] * len(jobs)
        pending = [i for i, (prefill, _, _) in enumerate(jobs) if prefill > 1e-8]
        while pending and budget > 1e-8:
            share = budget / len(pending)
            for i in pending:
                take = min(share, jobs[i][0] - allocation[i])
                allocation[i] += take
                budget -= take
            pending = [i for i in pending if jobs[i][0] - allocation[i] > 1e-8]
        step = self.step_seconds([context for _, _, context in jobs]) + sum(allocation) / self.prefill_tokens_per_s
        return [(allocation[i] / step, 0.0) if prefill > 1e-8 else (0.0, 1 / step)
                for i, (prefill, _, _) in enumerate(jobs)]
