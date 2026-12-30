from contextlib import contextmanager
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Callable, Iterator, List, Optional, Union


@dataclass(frozen=True)
class RuntimeReport:
    label: str
    elapsed_seconds: float
    elapsed_hours: float
    target_hours: float
    max_hours: float
    status: str
    message: str


class RuntimeChecker:
    def __init__(
        self,
        target_hours: float = 7.0,
        max_hours: float = 9.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if target_hours < 0 or max_hours <= 0 or target_hours > max_hours:
            raise ValueError("Invalid runtime budget thresholds")
        self.target_hours = float(target_hours)
        self.max_hours = float(max_hours)
        self._clock = clock
        self._start_time: Optional[float] = None
        self._current_label: str = "run"
        self.reports: List[RuntimeReport] = []

    def start(self, label: str = "run") -> None:
        self._current_label = label
        self._start_time = float(self._clock())

    def elapsed_seconds(self) -> float:
        if self._start_time is None:
            return 0.0
        return max(0.0, float(self._clock()) - self._start_time)

    def evaluate(self, elapsed_seconds: float, label: str = "run") -> RuntimeReport:
        safe_seconds = max(0.0, float(elapsed_seconds))
        elapsed_hours = safe_seconds / 3600.0
        if elapsed_hours > self.max_hours:
            status = "exceeded"
            message = (
                f"{label} exceeded max runtime budget: "
                f"{elapsed_hours:.2f}h > {self.max_hours:.2f}h"
            )
        elif elapsed_hours > self.target_hours:
            status = "warning"
            message = (
                f"{label} exceeded target runtime budget: "
                f"{elapsed_hours:.2f}h > {self.target_hours:.2f}h "
                f"(max {self.max_hours:.2f}h)"
            )
        else:
            status = "ok"
            message = (
                f"{label} within runtime budget: "
                f"{elapsed_hours:.2f}h <= {self.target_hours:.2f}h"
            )
        report = RuntimeReport(
            label=label,
            elapsed_seconds=safe_seconds,
            elapsed_hours=elapsed_hours,
            target_hours=self.target_hours,
            max_hours=self.max_hours,
            status=status,
            message=message,
        )
        self.reports.append(report)
        return report

    def checkpoint(self, label: str = "checkpoint") -> RuntimeReport:
        return self.evaluate(self.elapsed_seconds(), label=label)

    @contextmanager
    def track(self, label: str = "run") -> Iterator[None]:
        start_time = float(self._clock())
        try:
            yield
        finally:
            elapsed = max(0.0, float(self._clock()) - start_time)
            self.evaluate(elapsed, label=label)

    def save_log(self, path: Union[str, Path]) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "target_hours": self.target_hours,
            "max_hours": self.max_hours,
            "reports": [asdict(r) for r in self.reports],
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out_path
