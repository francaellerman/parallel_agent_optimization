from dataclasses import dataclass, field
import math


def _log_survival(z):
    if z < 8:
        return math.log(0.5 * math.erfc(z / math.sqrt(2)))
    # Avoid rounding the tail probability to zero.
    return -z * z / 2 - math.log(z) - math.log(2 * math.pi) / 2 + math.log(1 - 1 / z**2 + 3 / z**4)


@dataclass
class Metadata:
    prompt_tokens: int
    input_tokens: int
    response_tokens: int = 0
    turn: int = 0
    max_output_tokens: int = 1024
    cached_tokens: int = 0

    def output_features(self):
        return (1.0, math.log1p(self.prompt_tokens / 128), math.log1p(self.turn))

    def review_features(self):
        return (1.0, math.log1p(self.response_tokens / 128), math.log1p(self.prompt_tokens / 128))


@dataclass
class LogRegression:
    weights: list[float]
    covariance: list[list[float]] = field(default_factory=lambda: [
        [0.5, 0.0, 0.0], [0.0, 0.15, 0.0], [0.0, 0.0, 0.15]])
    noise: float = 0.65
    observations: int = 0

    def predict(self, features):
        mean = sum(w * x for w, x in zip(self.weights, features))
        variance = self.noise ** 2 + sum(features[i] * self.covariance[i][j] * features[j]
                                        for i in range(3) for j in range(3))
        return mean, math.sqrt(max(variance, 1e-12))

    def mean(self, features):
        mu, sigma = self.predict(features)
        return math.exp(min(50, mu + sigma * sigma / 2))

    def remaining_mean(self, features, elapsed):
        if elapsed <= 0:
            return self.mean(features)

        mu, sigma = self.predict(features)
        z = (math.log(elapsed) - mu) / sigma
        log_total = mu + sigma * sigma / 2 + _log_survival(z - sigma) - _log_survival(z)
        return max(0.0, elapsed * math.expm1(min(50, log_total - math.log(elapsed))))

    def update(self, features, value):
        cov_x = [sum(row[j] * features[j] for j in range(3)) for row in self.covariance]
        denominator = self.noise ** 2 + sum(x * c for x, c in zip(features, cov_x))
        error = math.log(value) - sum(w * x for w, x in zip(self.weights, features))

        self.weights = [w + c * error / denominator for w, c in zip(self.weights, cov_x)]
        self.covariance = [[self.covariance[i][j] - cov_x[i] * cov_x[j] / denominator
                            for j in range(3)] for i in range(3)]
        self.observations += 1

    def update_censored(self, features, lower_bound):
        # Hitting the token limit gives a lower bound, not the full response length.
        mu, sigma = self.predict(features)
        z = (math.log(lower_bound) - mu) / sigma
        ratio = math.exp(-z * z / 2 - math.log(2 * math.pi) / 2 - _log_survival(z))

        cov_x = [sum(row[j] * features[j] for j in range(3)) for row in self.covariance]
        self.weights = [w + c * ratio / sigma for w, c in zip(self.weights, cov_x)]
        reduction = min(1.0, max(0.0, ratio * (ratio - z))) / sigma**2
        self.covariance = [[self.covariance[i][j] - cov_x[i] * cov_x[j] * reduction
                            for j in range(3)] for i in range(3)]


@dataclass
class ServiceModel:
    shared_step_s: float = 0.008
    per_request_step_s: float = 0.003
    context_step_s_per_1k: float = 0.0003
    prefill_tokens_per_s: float = 4000.0
    max_num_batched_tokens: int = 2048

    def step_seconds(self, contexts):
        return (self.shared_step_s + self.per_request_step_s * len(contexts)
                + self.context_step_s_per_1k * sum(contexts) / 1024)
