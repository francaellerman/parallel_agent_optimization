from dataclasses import dataclass

from .models import positive


@dataclass(frozen=True)
class Prices:
    input_per_million: float = 0.20
    output_per_million: float = 0.60
    reserved_per_s: float = 0.0005
    minimum_lease_s: float = 10.0
    startup_s: float = 1.0
    startup_fee: float = 0.0
    label: str = "illustrative tariff; not a provider quote"

    def __post_init__(self):
        for name in ("input_per_million", "output_per_million", "reserved_per_s",
                     "minimum_lease_s", "startup_s", "startup_fee"):
            positive(getattr(self, name), name, allow_zero=True)

    def tokens(self, input_tokens, output_tokens):
        return (self.input_per_million * input_tokens + self.output_per_million * output_tokens) / 1e6

    def lease(self, seconds):
        return self.startup_fee + self.reserved_per_s * max(seconds, self.minimum_lease_s)
