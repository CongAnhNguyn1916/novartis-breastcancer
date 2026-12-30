from dataclasses import dataclass
from datetime import datetime, timezone
import json
import re
import subprocess
from typing import Callable, Optional, Tuple


@dataclass(frozen=True)
class QuotaStatus:
    status: str
    competition: str
    daily_limit: Optional[int]
    daily_used: Optional[int]
    remaining_daily: Optional[int]
    cli_supported: bool
    source: str
    message: str
    checked_at: str

    @property
    def can_submit(self) -> bool:
        return (
            self.status == "ok"
            and self.remaining_daily is not None
            and self.remaining_daily > 0
        )

    @property
    def blocks_auto_submit(self) -> bool:
        return not self.can_submit


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _unknown(
    competition: str,
    message: str,
    cli_supported: bool = False,
    source: str = "kaggle_cli",
    daily_limit: Optional[int] = None,
) -> QuotaStatus:
    return QuotaStatus(
        status="unknown",
        competition=competition,
        daily_limit=daily_limit,
        daily_used=None,
        remaining_daily=None,
        cli_supported=cli_supported,
        source=source,
        message=message,
        checked_at=_utc_now_iso(),
    )


def _to_int(value) -> Optional[int]:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.isdigit():
            return int(stripped)
    return None


def _parse_json_payload(payload) -> Tuple[Optional[int], Optional[int], Optional[int]]:
    if not isinstance(payload, dict):
        return None, None, None
    lower = {str(k).lower(): v for k, v in payload.items()}
    remaining = None
    used = None
    limit = None
    for key in ("remaining_daily", "remaining", "daily_remaining", "submissions_remaining", "remainingtoday"):
        if key in lower:
            remaining = _to_int(lower[key])
            if remaining is not None:
                break
    for key in ("daily_used", "used", "used_today", "submissions_used", "usedtoday", "count"):
        if key in lower:
            used = _to_int(lower[key])
            if used is not None:
                break
    for key in ("daily_limit", "limit", "max_daily", "maxdaily", "max_submissions_per_day", "maxperday"):
        if key in lower:
            limit = _to_int(lower[key])
            if limit is not None:
                break
    return limit, used, remaining


def _parse_text_payload(text: str) -> Tuple[Optional[int], Optional[int], Optional[int]]:
    remaining = None
    used = None
    limit = None

    rem_match = re.search(r"remaining[^0-9]*(\d+)", text, flags=re.IGNORECASE)
    if rem_match:
        remaining = int(rem_match.group(1))
    rem_prefix = re.search(r"(\d+)\s+remaining", text, flags=re.IGNORECASE)
    if remaining is None and rem_prefix:
        remaining = int(rem_prefix.group(1))

    used_match = re.search(r"used[^0-9]*(\d+)", text, flags=re.IGNORECASE)
    if used_match:
        used = int(used_match.group(1))

    limit_match = re.search(r"(?:daily\s+)?limit[^0-9]*(\d+)", text, flags=re.IGNORECASE)
    if limit_match:
        limit = int(limit_match.group(1))

    ratio_match = re.search(r"(\d+)\s*/\s*(\d+)", text)
    if ratio_match:
        first_num = int(ratio_match.group(1))
        second_num = int(ratio_match.group(2))
        if used is None:
            used = first_num
        if limit is None:
            limit = second_num

    return limit, used, remaining


def _is_unsupported_cli_output(text: str) -> bool:
    lowered = text.lower()
    markers = ("invalid choice", "unrecognized arguments", "unknown command", "no such command", "usage:")
    return any(marker in lowered for marker in markers)


def _is_auth_error(text: str) -> bool:
    lowered = text.lower()
    markers = ("unauthorized", "401", "403", "forbidden", "kaggle.json", "authentication", "credentials")
    return any(marker in lowered for marker in markers)


def check_quota(
    competition: str,
    max_daily_fallback: Optional[int] = None,
    runner: Optional[Callable] = None,
    timeout_seconds: int = 30,
) -> QuotaStatus:
    exec_runner = runner or subprocess.run
    cmd = ["kaggle", "competitions", "submission-limits", competition]
    try:
        proc = exec_runner(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except FileNotFoundError:
        return _unknown(
            competition=competition,
            message="kaggle CLI not found on PATH",
            cli_supported=False,
            daily_limit=max_daily_fallback,
        )
    except subprocess.TimeoutExpired:
        return _unknown(
            competition=competition,
            message=f"kaggle CLI timed out after {timeout_seconds}s",
            cli_supported=True,
            daily_limit=max_daily_fallback,
        )
    except Exception as exc:
        return _unknown(
            competition=competition,
            message=f"kaggle CLI error: {exc}",
            cli_supported=False,
            daily_limit=max_daily_fallback,
        )

    stdout = (proc.stdout or "").strip()
    stderr = (proc.stderr or "").strip()
    combined = "\n".join(part for part in (stdout, stderr) if part)

    if _is_unsupported_cli_output(combined):
        return _unknown(
            competition=competition,
            message=f"submission-limits subcommand unsupported: {combined}",
            cli_supported=False,
            daily_limit=max_daily_fallback,
        )

    if proc.returncode != 0:
        if _is_auth_error(combined):
            msg = f"kaggle authentication failed: {combined}"
        else:
            msg = f"kaggle CLI exited with code {proc.returncode}: {combined}"
        return _unknown(
            competition=competition,
            message=msg,
            cli_supported=True,
            daily_limit=max_daily_fallback,
        )

    if not stdout:
        return _unknown(
            competition=competition,
            message="empty response from kaggle CLI",
            cli_supported=True,
            daily_limit=max_daily_fallback,
        )

    limit = None
    used = None
    remaining = None
    try:
        parsed = json.loads(stdout)
        limit, used, remaining = _parse_json_payload(parsed)
    except json.JSONDecodeError:
        limit, used, remaining = _parse_text_payload(stdout)

    if limit is None and max_daily_fallback is not None and used is not None:
        limit = max_daily_fallback

    if remaining is None and limit is not None and used is not None:
        remaining = max(0, limit - used)

    if remaining is None:
        return _unknown(
            competition=competition,
            message=f"unable to parse quota from output: {stdout}",
            cli_supported=True,
            daily_limit=limit,
        )

    if used is None and limit is not None:
        used = max(0, limit - remaining)

    remaining = max(0, remaining)
    status = "exhausted" if remaining <= 0 else "ok"
    message = (
        f"daily quota exhausted (limit={limit}, used={used}, remaining=0)"
        if status == "exhausted"
        else f"daily quota available (limit={limit}, used={used}, remaining={remaining})"
    )
    return QuotaStatus(
        status=status,
        competition=competition,
        daily_limit=limit,
        daily_used=used,
        remaining_daily=remaining,
        cli_supported=True,
        source="kaggle_cli",
        message=message,
        checked_at=_utc_now_iso(),
    )


def list_submissions(
    competition: str,
    runner: Optional[Callable] = None,
    timeout_seconds: int = 30,
) -> Tuple[bool, str]:
    exec_runner = runner or subprocess.run
    cmd = ["kaggle", "competitions", "submissions", "-c", competition]
    try:
        proc = exec_runner(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except FileNotFoundError:
        return False, "kaggle CLI not found on PATH"
    except subprocess.TimeoutExpired:
        return False, f"kaggle CLI timed out after {timeout_seconds}s"
    except Exception as exc:
        return False, f"kaggle CLI error: {exc}"

    stdout = (proc.stdout or "").strip()
    stderr = (proc.stderr or "").strip()
    if proc.returncode != 0:
        detail = stderr or stdout or f"exit code {proc.returncode}"
        return False, detail
    return True, stdout
