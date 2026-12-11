from dataclasses import dataclass

from .models import positive


@dataclass
class Prices:
    input_cost_per_million_tokens: float = 0.20
    output_cost_per_million_tokens: float = 0.60
    reserved_cost_per_second: float = 0.0005
    minimum_rental_seconds: float = 10.0
    startup_seconds: float = 1.0
    startup_cost: float = 0.0

    def __post_init__(self):
        for name in ("input_cost_per_million_tokens", "output_cost_per_million_tokens", "reserved_cost_per_second",
                     "minimum_rental_seconds", "startup_seconds", "startup_cost"):
            positive(getattr(self, name), name, allow_zero=True)

    def token_cost(self, input_tokens, output_tokens):
        return (self.input_cost_per_million_tokens * input_tokens
                + self.output_cost_per_million_tokens * output_tokens) / 1e6

    def rental_cost(self, duration_seconds):
        return self.startup_cost + self.reserved_cost_per_second * max(duration_seconds, self.minimum_rental_seconds)
