"""A record's files and its comparable-group key: the contract any producer of
records follows."""

from hashlib import sha256
from typing import Any

import pandas as pd

from modeldev.evaluation import _CALENDAR_COLUMNS, PreparedStudy
from modeldev.resolved_study import ResolvedStudy, study_config_hash
from modeldev.study_config import GROUP_PROTOCOL_KEYS

# The protocol's settings, less where the inputs live and where a study uploads.
_PROTOCOL_KEYS = tuple(
    key
    for key in dict.fromkeys(dotted.split(".")[0] for dotted in GROUP_PROTOCOL_KEYS)
    if key not in ("inputs", "storage")
)


def _row(values: tuple[Any, ...]) -> str:
    """Dates as ISO dates and every other value as ``repr``, tab-separated."""
    return "\t".join(
        value.date().isoformat() if isinstance(value, pd.Timestamp) else repr(value)
        for value in values
    )


def _data_hash(
    panel: pd.DataFrame,
    calendar: pd.DataFrame,
    start_months: dict[str, tuple[int, ...]],
    pairs: dict[str, tuple[dict[str, Any], ...]],
    horizon: int,
) -> str:
    """The rows every score reads, up to the last scored week; Python's own text
    form, since no library promises a stable one."""
    last = max(
        pd.Timestamp(pair["origin"]) + pd.Timedelta(weeks=pair["horizon"])
        for window_pairs in pairs.values()
        for pair in window_pairs
    )
    lines = [
        f"start_months {window} {' '.join(map(str, start_months[window]))}"
        for window in sorted(start_months)
    ]
    # float32 y holds its float64 widening's values, yet scores differently.
    lines += [f"horizon {horizon}", f"y_dtype {panel['y'].dtype}"]
    scored = panel[panel["ds"] <= last].sort_values(["unique_id", "ds"])
    columns = (scored[c].tolist() for c in ("unique_id", "ds", "y"))
    lines += map(_row, zip(*columns, strict=True))
    weeks = calendar[calendar["ds"] <= last].sort_values("ds")
    columns = (weeks[c].tolist() for c in _CALENDAR_COLUMNS)
    lines += map(_row, zip(*columns, strict=True))
    text = "".join(f"{line}\n" for line in lines)
    return f"sha256:{sha256(text.encode()).hexdigest()}"


def comparable_group_key(
    prepared: PreparedStudy, resolved: ResolvedStudy
) -> dict[str, str]:
    """Two hashes that records of one comparable group share: the protocol's and the
    data's, so a mismatch says which part differs.

    The protocol part covers the group protocol's settings and the averaging rule;
    the data part, the windows and the panel and calendar rows a score reads. Neither
    covers input locations, the bucket, or a study's own features and file.

    Args:
        prepared: ``prepare_study``'s result.
        resolved: ``resolve_study`` of the prepared config.

    Returns:
        dict[str, str]: ``{"protocol": "sha256:…", "data": "sha256:…"}``.
    """
    study = resolved.content["study"]
    protocol = {key: study[key] for key in _PROTOCOL_KEYS}
    protocol["averaging"] = resolved.content["objective"]["averaging"]
    return {
        "protocol": study_config_hash(protocol),
        "data": _data_hash(
            prepared.panel,
            prepared.calendar,
            prepared.start_months,
            prepared.pairs,
            prepared.config.validation_periods.forecast_horizon_months,
        ),
    }
