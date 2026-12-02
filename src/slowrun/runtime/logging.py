"""Run output and parameter summaries without a logging-service dependency.

Adapted from Q Labs Slowrun; see THIRD_PARTY_NOTICES for attribution.
"""

from __future__ import annotations

import os
import time


def module_summary(model):
    rows = []
    for name, child in model.named_children():
        count = sum(p.numel() for p in child.parameters())
        rows.append({"module": name, "parameters": count})
    rows.append(
        {
            "module": "top_level_scalars",
            "parameters": sum(p.numel() for p in model.parameters(recurse=False))
        }
    )
    for row in rows:
        print(f"{row['module']:<22} {row['parameters']:>14,}")
    total = sum(p.numel() for p in model.parameters())
    print(f"{'TOTAL':<22} {total:>14,}")
    return rows


class DummyWandb:
    """The upstream no-op tracking interface for runs without W&B."""

    def __init__(self):
        self.summary = {}

    def log(self, *args, **kwargs):
        pass

    def finish(self):
        pass


class TeeStream:
    """Save terminal output to file."""

    def __init__(self, *streams):
        if not streams:
            raise ValueError("At least one output stream is required")
        self.streams = streams
        self.encoding = getattr(streams[0], "encoding", "utf-8")

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
        return len(data)

    def flush(self):
        for stream in self.streams:
            stream.flush()

    def isatty(self):
        return any(getattr(stream, "isatty", lambda: False)() for stream in self.streams)

    def fileno(self):
        return self.streams[0].fileno()


def resolve_run_dir(run_name=None, runs_dir="runs"):
    """Return the run name and path without creating directories."""
    if run_name:
        actual_run_name = run_name
    else:
        actual_run_name = time.strftime('%Y%m%d_%H%M%S')
    return actual_run_name, os.path.join(runs_dir, actual_run_name)
