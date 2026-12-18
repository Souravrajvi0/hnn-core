"""Centralized logging configuration for HNN-Core.

Library modules obtain loggers with ``logging.getLogger(__name__)`` (all of them
live under the ``hnn_core`` namespace). Progress messages are shown by default, as
they were when they were written with ``print``: importing HNN-Core attaches a
handler to the ``hnn_core`` logger that writes INFO messages to ``sys.stdout``.
If ``HNN_CORE_LOG_FILE`` is set at import time, the same messages are also
appended to that file. Users change this with :func:`configure_logging`, and the
``verbose`` options of the simulation functions decide which messages are emitted
at all.
"""

import logging
import multiprocessing
import os
import sys
import warnings

_LOGGER_NAME = "hnn_core"
LOG_FILE_ENV_VAR = "HNN_CORE_LOG_FILE"
LOG_LEVEL_ENV_VAR = "HNN_CORE_LOG_LEVEL"
LOG_STREAM_ENV_VAR = "HNN_CORE_LOG_STREAM"
LOG_PROPAGATE_ENV_VAR = "HNN_CORE_LOG_PROPAGATE"
LOG_FILE_PER_PROCESS_ENV_VAR = "HNN_CORE_LOG_FILE_PER_PROCESS"

_STREAM_FORMAT = "%(message)s"
_FILE_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"

_UNSET = object()

# Marks handlers installed by ``configure_logging`` so that repeated calls
# only ever replace our own handlers, never ones owned by the host application.
_OWNED_ATTR = "_hnn_core_owned"

# Legacy MPI flag; prefer :func:`logging_env_for_subprocess` env keys.
_CHILD_STDOUT_SILENCE_FLAG = "--silence-hnn-logging"

_WARNED_CUSTOM_STREAM = False

# Effective settings propagated to parallel workers (``log_file_base`` has no pid).
_WORKER_SNAPSHOT = {
    "level": logging.INFO,
    "stream": True,
    "log_file_base": None,
    "propagate": False,
}

logger = logging.getLogger(_LOGGER_NAME)
logger.addHandler(logging.NullHandler())


class _StdoutHandler(logging.StreamHandler):
    """Handler that writes to whatever ``sys.stdout`` is when each message is emitted.

    A normal ``StreamHandler`` keeps the stream object from construction time, so
    output redirection after import (e.g. the GUI or
    ``contextlib.redirect_stdout``) would not affect log messages while ``print()``
    still follows the new stdout. Resolving ``sys.stdout`` on each emit matches
    ``print()`` and keeps redirects working.
    """

    def __init__(self, level=logging.NOTSET):
        super().__init__(stream=None)
        self.setLevel(level)

    @property
    def stream(self):
        return sys.stdout

    @stream.setter
    def stream(self, value):
        # ``StreamHandler.__init__`` assigns ``self.stream``; we always follow
        # the current ``sys.stdout`` instead of a snapshot taken at init.
        return


def _resolve_level(level):
    if isinstance(level, str):
        resolved = logging.getLevelName(level.upper())
        if not isinstance(resolved, int):
            raise ValueError(f"Unknown logging level: {level!r}")
        return resolved
    if isinstance(level, int) and not isinstance(level, bool):
        return level
    raise TypeError(f"level must be an int or str, got {type(level).__name__}")


def _resolve_level_from_env(value):
    """Parse ``HNN_CORE_LOG_LEVEL`` (name or numeric string)."""
    if value is None or value == "":
        return None
    if value.isdigit():
        return int(value)
    return _resolve_level(value)


def _remove_owned_handlers():
    for handler in list(logger.handlers):
        if getattr(handler, _OWNED_ATTR, False):
            logger.removeHandler(handler)
            handler.close()


def _mark_owned(handler):
    setattr(handler, _OWNED_ATTR, True)
    return handler


def _env_log_file():
    value = os.environ.get(LOG_FILE_ENV_VAR)
    if value is None or value == "":
        return None
    return value


def _owned_file_handler(log_file):
    handler = logging.FileHandler(os.fspath(log_file), encoding="utf-8")
    handler.setFormatter(logging.Formatter(_FILE_FORMAT))
    return _mark_owned(handler)


def _stream_for_worker_snapshot(stream):
    """Map parent ``stream`` to a bool for worker processes."""
    global _WARNED_CUSTOM_STREAM
    if stream is True:
        return True
    if stream is False:
        return False
    if not _WARNED_CUSTOM_STREAM:
        warnings.warn(
            "Custom stream objects in configure_logging(stream=...) cannot be "
            "recreated in parallel worker processes; workers will not write "
            "to that stream.",
            RuntimeWarning,
            stacklevel=3,
        )
        _WARNED_CUSTOM_STREAM = True
    return False


def _update_worker_snapshot(level, stream, log_file_base, propagate):
    _WORKER_SNAPSHOT.update(
        level=_resolve_level(level),
        stream=_stream_for_worker_snapshot(stream),
        log_file_base=os.fspath(log_file_base) if log_file_base else None,
        propagate=propagate,
    )


def _configure_handlers(level, stream, log_file, propagate):
    """Replace only HNN-Core-owned handlers (no snapshot update)."""
    new_handlers = []
    if stream:
        stream_handler = (
            _StdoutHandler() if stream is True else logging.StreamHandler(stream)
        )
        stream_handler.setFormatter(logging.Formatter(_STREAM_FORMAT))
        new_handlers.append(_mark_owned(stream_handler))
    if log_file is not None:
        new_handlers.append(_owned_file_handler(log_file))

    _remove_owned_handlers()
    for handler in new_handlers:
        logger.addHandler(handler)
    logger.setLevel(_resolve_level(level))
    logger.propagate = propagate


def configure_logging(
    level="INFO", log_file=_UNSET, stream=True, propagate=False, *, _update_snapshot=True
):
    """Configure HNN-Core logging output.

    By default (when this function is never called), INFO messages are written to
    ``sys.stdout``. If ``HNN_CORE_LOG_FILE`` is set when HNN-Core is imported, they
    are also appended to that file without calling this function. Calling this
    function replaces the handlers installed by HNN-Core itself, i.e. the default
    handler or those of a previous call; handlers added to the ``hnn_core`` logger
    by other code are left untouched.

    Parameters
    ----------
    level : int | str, default="INFO"
        Logging level for the ``hnn_core`` logger, e.g. ``"DEBUG"``, ``"INFO"``,
        ``"WARNING"``, ``"ERROR"`` or ``"CRITICAL"``.
    log_file : str | path-like | None
        If given, messages are also appended to this file together with
        timestamps, levels and logger names. If the default argument is used, the
        path in the ``HNN_CORE_LOG_FILE`` environment variable is used when it is
        set. Passing ``None`` explicitly disables file logging and ignores the
        environment variable.
    stream : bool | file-like, default=True
        Where to write messages (without decoration). True writes to
        ``sys.stdout`` (as by default), False disables terminal output, and a
        file-like object (e.g. ``sys.stderr``) writes there.
    propagate : bool, default=False
        Whether records should also reach the root logger's handlers. This is
        False by default so that messages are not printed twice when the host
        application has configured the root logger (e.g. ``logging.basicConfig``).

    Notes
    -----
    ``JoblibBackend`` (``n_jobs > 1``), :class:`~hnn_core.batch_simulate.BatchSimulate`,
    and MPI child processes do not share this process' handlers. The parent captures
    a snapshot when dispatching parallel work; workers apply it at task start.
    File logging in workers uses a **per-process** path ``<log_file>.<pid>`` (append
    mode) so multiple processes never share one :class:`logging.FileHandler`.
    Custom ``stream`` objects cannot be recreated in workers; only ``stream=True``
    or ``False`` is propagated. Simulation progress is still gated by ``verbose``.

    Returns
    -------
    logger : logging.Logger
        The ``hnn_core`` logger.
    """
    level = _resolve_level(level)
    if log_file is _UNSET:
        effective_log_file = _env_log_file()
    else:
        effective_log_file = log_file

    _configure_handlers(level, stream, effective_log_file, propagate)
    if _update_snapshot:
        _update_worker_snapshot(level, stream, effective_log_file, propagate)
    return logger


def set_log_level(level):
    """Set the level of the ``hnn_core`` logger without touching handlers."""
    level = _resolve_level(level)
    logger.setLevel(level)
    _WORKER_SNAPSHOT["level"] = level


def get_worker_logging_config():
    """Return a pickle-safe copy of the parent's logging settings for workers."""
    return {**_WORKER_SNAPSHOT, "parent_pid": os.getpid()}


def _worker_log_file_path(log_file_base):
    if not log_file_base:
        return None
    return f"{os.fspath(log_file_base)}.{os.getpid()}"


def apply_worker_logging_config(config):
    """Apply settings from :func:`get_worker_logging_config` in a worker process."""
    if not config:
        return
    if os.getpid() == config.get("parent_pid"):
        return
    log_file = _worker_log_file_path(config.get("log_file_base"))
    _configure_handlers(
        config["level"],
        config["stream"],
        log_file,
        config["propagate"],
    )
    # Keep the in-process snapshot aligned so nested parallel (batch worker → Joblib)
    # calls get_worker_logging_config() with the same effective settings.
    _WORKER_SNAPSHOT.update(
        {
            "level": _resolve_level(config["level"]),
            "stream": config["stream"],
            "log_file_base": (
                os.fspath(config["log_file_base"])
                if config.get("log_file_base")
                else None
            ),
            "propagate": config["propagate"],
        }
    )


def logging_env_for_subprocess():
    """Environment entries for MPI (and other subprocess) children."""
    snap = _WORKER_SNAPSHOT
    return {
        LOG_LEVEL_ENV_VAR: str(snap["level"]),
        LOG_STREAM_ENV_VAR: "1" if snap["stream"] else "0",
        LOG_PROPAGATE_ENV_VAR: "1" if snap["propagate"] else "0",
        LOG_FILE_ENV_VAR: snap["log_file_base"] or "",
        LOG_FILE_PER_PROCESS_ENV_VAR: "1" if snap["log_file_base"] else "0",
    }


def apply_subprocess_logging_env():
    """Apply logging env injected by the parent (MPI child processes)."""
    level = _resolve_level_from_env(os.environ.get(LOG_LEVEL_ENV_VAR))
    if level is None:
        level = logging.INFO
    stream = os.environ.get(LOG_STREAM_ENV_VAR, "1") != "0"
    propagate = os.environ.get(LOG_PROPAGATE_ENV_VAR, "0") == "1"
    log_base = _env_log_file()
    if log_base and os.environ.get(LOG_FILE_PER_PROCESS_ENV_VAR) == "1":
        log_file = _worker_log_file_path(log_base)
    else:
        log_file = log_base
    _configure_handlers(level, stream, log_file, propagate)


def _parent_displays_info():
    """Whether this process would write INFO messages to a stream (not a file)."""
    if not logger.isEnabledFor(logging.INFO):
        return False
    for handler in logger.handlers:
        if isinstance(handler, logging.FileHandler):
            continue
        if not isinstance(handler, logging.StreamHandler):
            continue
        if handler.level == logging.NOTSET or handler.level <= logging.INFO:
            return True
    return False


def _apply_parent_logging_from_argv(argv):
    """Configure an MPI child from subprocess env (and optional legacy flag)."""
    apply_subprocess_logging_env()
    if _CHILD_STDOUT_SILENCE_FLAG in argv:
        owned_file = None
        for handler in logger.handlers:
            if isinstance(handler, logging.FileHandler) and getattr(
                handler, _OWNED_ATTR, False
            ):
                owned_file = handler.baseFilename
                break
        _configure_handlers(logger.level, False, owned_file, logger.propagate)


def _install_default_handler():
    """Stdout at import; optional file on the main process only."""
    log_file = None
    if multiprocessing.parent_process() is None:
        log_path = _env_log_file()
        if log_path and os.environ.get(LOG_FILE_PER_PROCESS_ENV_VAR) != "1":
            log_file = log_path
    try:
        _configure_handlers(logging.INFO, True, log_file, False)
    except OSError as err:
        if log_file is not None:
            warnings.warn(
                f"Could not open {LOG_FILE_ENV_VAR}={log_file!r} for logging: {err}",
                RuntimeWarning,
                stacklevel=2,
            )
            _configure_handlers(logging.INFO, True, None, False)
            log_file = None
        else:
            raise
    _update_worker_snapshot(logging.INFO, True, log_file, False)


_install_default_handler()