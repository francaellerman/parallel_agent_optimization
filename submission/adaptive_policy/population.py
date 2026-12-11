"""Fitted SWE-chat estimates with a separate copy for each user.

Human windows include waiting and interruptions, not just active review."""

from dataclasses import asdict, dataclass, field
import copy
import json
from pathlib import Path

from .models import LogRegression, Metadata, positive


@dataclass
class Population:
    window: LogRegression
    output: LogRegression
    evidence: dict
    window_observations: int = 0
    output_observations: int = 0
    seen_events: set = field(default_factory=set, repr=False)
    tool: LogRegression | None = None
    call_outcomes: list | None = None

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        if data.get("schema_version") != 1 or data.get("kind") not in ("swe_chat_population", "swe_chat_user_profile"):
            raise ValueError("unsupported population/profile schema")
        if data.get("human_target") != "elapsed_response_window_seconds":
            raise ValueError("human target must explicitly identify elapsed response windows")
        return cls(LogRegression(**data["window"]), LogRegression(**data["output"]),
                   data["evidence"], data.get("window_observations", 0),
                   data.get("output_observations", 0), set(data.get("seen_events", [])),
                   LogRegression(**data["tool"]) if "tool" in data else None, data.get("call_outcomes"))

    def new_user(self):
        if self.window_observations or self.output_observations or self.seen_events:
            raise ValueError("create new users from the population, not another user's profile")
        return copy.deepcopy(self)

    def observe_window(self, *, event_id, metadata, window_started_s, prompt_sent_s):
        """Update after the user replies, using the previous prompt and response.

        Those lengths were known when the window opened. The new prompt is not
        a feature. Windows for different agents may overlap.
        """
        positive(window_started_s, "window_started_s", allow_zero=True)
        positive(prompt_sent_s, "prompt_sent_s", allow_zero=True)
        positive(prompt_sent_s - window_started_s, "window duration")
        if self._seen(event_id):
            return False
        self.window.update(metadata.review_features(), prompt_sent_s - window_started_s)
        self.window_observations += 1
        self.seen_events.add(event_id)
        return True

    def observe_output(self, *, event_id, metadata, output_tokens, truncated=False, next_phase=None):
        if type(output_tokens) is not int or output_tokens <= 0:
            raise ValueError("output_tokens must be a positive integer")
        if next_phase is not None and next_phase not in ("review", "tool", "done"):
            raise ValueError("invalid next_phase")
        if self._seen(event_id):
            return False
        method = self.output.update_censored if truncated else self.output.update
        method(metadata.output_features(), output_tokens)
        self.output_observations += 1
        if next_phase is not None and not truncated and self.call_outcomes is not None:
            self.call_outcomes[("review", "tool", "done").index(next_phase)] += 1
        self.seen_events.add(event_id)
        return True

    def observe_tool(self, *, event_id, seconds):
        positive(seconds, "tool interval")
        if self.tool is None:
            raise ValueError("this population has no fitted tool model")
        if self._seen(event_id):
            return False
        self.tool.update((1, 0, 0), seconds)
        self.seen_events.add(event_id)
        return True

    def _seen(self, event_id):
        if not isinstance(event_id, str) or not event_id:
            raise ValueError("event_id must be a nonempty stable identifier")
        return event_id in self.seen_events

    def save(self, path):
        data = {"schema_version": 1, "kind": "swe_chat_user_profile",
                "human_target": "elapsed_response_window_seconds",
                "window": asdict(self.window), "output": asdict(self.output),
                "evidence": self.evidence, "window_observations": self.window_observations,
                "output_observations": self.output_observations,
                "seen_events": sorted(self.seen_events)}
        if self.tool is not None:
            data["tool"] = asdict(self.tool)
        if self.call_outcomes is not None:
            data["call_outcomes"] = self.call_outcomes
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        temporary.replace(path)
