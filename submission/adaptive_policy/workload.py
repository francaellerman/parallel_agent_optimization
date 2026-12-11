from dataclasses import dataclass
import statistics


@dataclass
class Workload:
    completed: int
    continued: int
    input_growth: float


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


    def observe(self, finished):
        self.completed += bool(finished)
        self.continued += not finished
