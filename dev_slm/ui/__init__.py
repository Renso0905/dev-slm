"""Local Dev-SLM Workbench & Monitor UI (zero external web dependencies)."""

from __future__ import annotations

from dev_slm.ui.server import WorkbenchRegistry, create_workbench_server

__all__ = ["WorkbenchRegistry", "create_workbench_server"]
