"""
UI Logger — bridges Python logging → Streamlit st.status live log panel.

Usage (inside any Streamlit callback):
    from streamlit.ui_logger import operation_status

    with operation_status("Running AI pipeline…") as log_panel:
        result = pipeline.match_candidates(...)
        log_panel.success("Pipeline complete.")

How it works:
  - Attaches a UILogHandler to the root logger for the duration of the `with` block.
  - The handler appends structured records to a plain list (thread-safe via GIL for
    list.append; no extra locking needed for single-writer, single-reader use).
  - The context manager yields a _LogPanel helper that the caller can use to write
    final success/error messages into the same st.status container.
  - On exit the handler is detached, leaving the root logger clean.
"""

from __future__ import annotations

import logging
import threading
from contextlib import contextmanager
from typing import Generator

import streamlit as st

# ── severity → label prefix mapping ─────────────────────────────────────────

_LEVEL_ICON: dict[int, str] = {
    logging.DEBUG:    "[debug]",
    logging.INFO:     "[info]",
    logging.WARNING:  "[warn]",
    logging.ERROR:    "[error]",
    logging.CRITICAL: "[critical]",
}

_LEVEL_LABEL: dict[int, str] = {
    logging.DEBUG: "DEBUG",
    logging.INFO: "INFO",
    logging.WARNING: "WARN",
    logging.ERROR: "ERROR",
    logging.CRITICAL: "CRITICAL",
}

# Loggers whose output is too noisy for the UI (transitive deps, etc.)
_BLOCKED_PREFIXES = (
    "httpx", "httpcore", "openai._base_client", "chromadb",
    "urllib3", "asyncio", "multipart",
)


# ── Handler ───────────────────────────────────────────────────────────────────

class UILogHandler(logging.Handler):
    """
    Logging handler that appends formatted records to a shared list.
    The list is owned by the caller and rendered into a Streamlit container.
    """

    def __init__(self, records: list[dict]) -> None:
        super().__init__(level=logging.INFO)
        self._records = records
        self._lock = threading.Lock()

    def emit(self, record: logging.LogRecord) -> None:
        # Skip noisy third-party loggers
        if record.name.startswith(_BLOCKED_PREFIXES):
            return
        try:
            msg = self.format(record)
            entry = {
                "level": record.levelno,
                "icon": _LEVEL_ICON.get(record.levelno, "•"),
                "label": _LEVEL_LABEL.get(record.levelno, "INFO"),
                "logger": record.name.split(".")[-1],   # last segment only
                "msg": record.getMessage(),
            }
            with self._lock:
                self._records.append(entry)
        except Exception:
            self.handleError(record)


# ── Log panel helper ──────────────────────────────────────────────────────────

class _LogPanel:
    """
    Thin wrapper around the st.status container so the caller can call
    .success() / .error() / .info() to update the status badge, and
    .write() to push an extra message into the log area.
    """

    def __init__(self, status_ctx, log_container, records: list[dict]) -> None:
        self._status = status_ctx
        self._container = log_container
        self._records = records

    def _flush(self) -> None:
        """Re-render all buffered log records into the container."""
        self._container.empty()
        with self._container.container():
            for entry in self._records:
                lvl = entry["level"]
                text = f"{entry['icon']} **{entry['logger']}** — {entry['msg']}"
                if lvl >= logging.ERROR:
                    st.error(text)
                elif lvl >= logging.WARNING:
                    st.warning(text)
                else:
                    st.markdown(
                        f"<div style='font-size:13px;color:#374151;padding:2px 0'>{text}</div>",
                        unsafe_allow_html=True,
                    )

    def success(self, message: str = "Done.") -> None:
        self._flush()
        self._status.update(label=message, state="complete", expanded=False)

    def error(self, message: str = "An error occurred.") -> None:
        self._flush()
        self._status.update(label=message, state="error", expanded=True)

    def warning(self, message: str) -> None:
        self._flush()
        self._status.update(label=message, state="complete", expanded=True)


# ── Public context manager ────────────────────────────────────────────────────

@contextmanager
def operation_status(
    label: str,
    *,
    expanded: bool = True,
) -> Generator[_LogPanel, None, None]:
    """
    Context manager that wraps a pipeline operation with a live Streamlit
    st.status panel showing real-time log output.

    Args:
        label:    Title shown in the st.status header while running.
        expanded: Whether the log panel starts expanded (default True).

    Yields:
        A _LogPanel instance the caller uses to set the final state.

    Example::

        with operation_status("Matching candidates…") as log_panel:
            result = pipeline.match_candidates(jd)
            log_panel.success(f"Found {len(result)} candidates.")
    """
    records: list[dict] = []
    handler = UILogHandler(records)

    root_logger = logging.getLogger()
    root_logger.addHandler(handler)

    with st.status(label, expanded=expanded) as status_ctx:
        log_container = st.empty()
        panel = _LogPanel(status_ctx, log_container, records)

        try:
            yield panel
            # If the caller didn't call panel.success/error explicitly, auto-close.
            panel._flush()
            status_ctx.update(state="complete", expanded=False)
        except Exception:
            panel._flush()
            status_ctx.update(state="error", expanded=True)
            raise
        finally:
            root_logger.removeHandler(handler)
