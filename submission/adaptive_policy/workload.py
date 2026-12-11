"""Estimate follow-up counts from completed workflows.

Fit on calibration runs only. The end of a SWE-chat file does not tell us
whether the task finished."""

from dataclasses import dataclass
import math
import statistics


@dataclass
class Workload:
    completed: int
    continued: int
    input_growth: float

    def __post_init__(self):
        if any(type(n) is not int or n < 0 for n in (self.completed, self.continued)):
            raise ValueError("workflow counts must be nonnegative integers")
        if not math.isfinite(self.input_growth) or self.input_growth < 0:
            raise ValueError("input growth must be finite and nonnegative")

    @classmethod
    def fit(cls, trials):
        completed = continued = 0
        growth = []
        for trial in trials:
            for agent in trial["agents"]:
                rows = agent["turns"]
                if not rows:
                    continue
                completed += 1
                continued += len(rows) - 1
                for previous, row in zip(rows, rows[1:]):
                    previous_tokens = previous["usage"]["prompt_tokens"] + previous["usage"]["completion_tokens"]
                    growth.append(max(0, row["usage"]["prompt_tokens"] - previous_tokens))
        if not completed or not growth:
            raise ValueError("calibration needs completed multi-turn workflows")
        return cls(completed, continued, statistics.fmean(growth))

    def sample_calls(self, rng):
        probability = rng.betavariate(self.completed + 1, self.continued + 1)
        probability = min(1 - 1e-12, max(1e-12, probability))
        return int(math.log1p(-rng.random()) / math.log1p(-probability))

    def observe(self, finished):
        self.completed += bool(finished)
        self.continued += not finished
