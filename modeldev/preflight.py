"""Check a study's model on one fold before the study fits anything else."""

import inspect
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tsbricks.runner import dynamic_import

from modeldev._train import BacktestOutputs, _require_written_model
from modeldev.evaluation import PreparedStudy, _backtest, _hyperparameters, _origins
from modeldev.resolved_study import canonical_json
from modeldev.study_config import _DATA_PARAMETERS


@dataclass(frozen=True)
class _NotJson:
    """A received value canonical JSON cannot write, kept by its type's name."""

    type_name: str


def _snapshot(value: Any) -> str | _NotJson:
    """The value as canonical JSON at the moment it is received."""
    try:
        return canonical_json(value)
    except TypeError:
        return _NotJson(type(value).__name__)


def _recorded_run(
    run: Callable[[], BacktestOutputs], wrapper_path: str, fit_path: str
) -> tuple[BacktestOutputs, list[dict[str, str | _NotJson]]]:
    """``run``, with the declared fit replaced in the wrapper's module by a recorder
    snapshotting the hyperparameters it receives, with no defaults applied."""
    wrapper, fit = dynamic_import(wrapper_path), dynamic_import(fit_path)
    module, name = sys.modules[wrapper.__module__], fit.__name__
    # Another object under the fit's name would be replaced, and the run would call
    # the declared fit where trials call the wrapper's own.
    if getattr(module, name, None) is not fit:
        raise ValueError(
            f"The module of model.fit_predict_callable {wrapper_path!r} does not bind "
            f"{name!r} to model.fit_callable {fit_path!r}, so the preflight cannot see "
            "what the wrapper hands its fit."
        )
    signature = inspect.signature(fit)
    received: list[dict[str, str | _NotJson]] = []

    # Snapshots at entry, never raising, so a value changed after the call is seen
    # as received, and a refusal never surfaces inside a wrapper that might catch it.
    def _recorder(*args: Any, **kwargs: Any) -> Any:
        arguments = signature.bind(*args, **kwargs).arguments
        received.append(
            {
                key: _snapshot(value)
                for key, value in arguments.items()
                if key not in _DATA_PARAMETERS
            }
        )
        return fit(*args, **kwargs)

    setattr(module, name, _recorder)
    try:
        outputs = run()
    finally:
        setattr(module, name, fit)
    return outputs, received


def _require_the_fit_received(
    received: list[dict[str, str | _NotJson]],
    expected: dict[str, Any],
    wrapper_path: str,
    fit_path: str,
) -> None:
    """Compared as canonical JSON, where ``True`` and ``1.0`` differ from ``1``."""
    if not received:
        raise ValueError(
            f"model.fit_predict_callable {wrapper_path!r} never called "
            f"model.fit_callable {fit_path!r} through its module global, so no study "
            "hyperparameter is known to reach the fit."
        )
    wanted = {key: canonical_json(value) for key, value in expected.items()}
    for arguments in received:
        for key, value in arguments.items():
            if isinstance(value, _NotJson):
                raise ValueError(
                    f"model.fit_callable {fit_path!r} received {key!r} of type "
                    f"{value.type_name}, which canonical JSON cannot write; pass on "
                    "the plain Python value the study gives."
                )
        if arguments != wanted:
            changed = [
                key
                for key in sorted(wanted.keys() & arguments.keys())
                if arguments[key] != wanted[key]
            ]
            raise ValueError(
                f"model.fit_callable {fit_path!r} received other hyperparameters than "
                f"the study's: missing {sorted(expected.keys() - arguments.keys())}, "
                f"added {sorted(arguments.keys() - expected.keys())}, changed "
                f"{changed}. model.fit_predict_callable {wrapper_path!r} must pass on "
                "exactly what it is given."
            )


def _require_a_saved_model(model_obj: Any, save_path: str) -> None:
    """Save into an empty temporary directory, as Train's final fit saves."""
    if model_obj is None:
        raise ValueError(
            f"model.save_callable {save_path!r} is declared, but "
            "model.fit_predict_callable returned no model to save."
        )
    with tempfile.TemporaryDirectory() as directory:
        dynamic_import(save_path)(model_obj, Path(directory))
        try:
            _require_written_model(Path(directory))
        except ValueError as error:
            raise ValueError(f"model.save_callable {save_path!r}: {error}") from error


def run_preflight(prepared: PreparedStudy) -> None:
    """Run the model on the whole panel at validation's earliest origin, each
    searched parameter at its lower bound, and check what a study relies on.

    A declared fit must receive exactly the study's hyperparameters, and a declared
    save callable must write the model, whatever the study's ``fold_artifacts``.

    Args:
        prepared: The study, prepared up to its fold selections.

    Raises:
        ValueError: If the fold fails, its forecast malformed included; if the
            wrapper does not call its declared fit through its module global, or the
            fit receives other hyperparameters; or if a declared save callable gets
            no model or writes nothing.
    """
    model = prepared.config.model
    sampled = {name: space.low for name, space in prepared.config.search_space.items()}
    origin = min(_origins(prepared.pairs["validation"]))

    def _run() -> BacktestOutputs:
        return _backtest(
            prepared,
            block="model",
            sampled=sampled,
            window="validation",
            origins=frozenset({origin}),
            return_fold_artifacts="all" if model.save_callable else None,
        )

    if model.fit_callable is None:
        outputs = _run()
    else:
        outputs, received = _recorded_run(
            _run, model.fit_predict_callable, model.fit_callable
        )
        _require_the_fit_received(
            received,
            _hyperparameters(model, sampled),
            model.fit_predict_callable,
            model.fit_callable,
        )
    if model.save_callable is not None:
        _require_a_saved_model(
            outputs.fold_artifacts[origin].model, model.save_callable
        )
