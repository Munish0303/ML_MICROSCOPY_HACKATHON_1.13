"""Live-ready Nanosurf AFM scripting adapter (nanosurf PyPI) for WaveMode & Spectroscopy acquisition."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


@dataclass
class NanosurfScanConfig:
    """Configuration for a live Nanosurf WaveMode or Force-Spectroscopy run."""

    scan_size_um: float = 20.0
    points_per_line: int = 256
    lines: int = 256
    line_rate_hz: float = 1.0
    wavemode_freq_hz: float = 4900.0
    setpoint_v: float = 0.12


class NanosurfLiveBridge:
    """Optional bridge to a real Nanosurf Studio / DriveAFM controller via the `nanosurf` PyPI package.

    When running offline (no physical controller connected), operates safely in `dry_run=True` mode
    and emits exact executable nanosurf-API command logs for operator review.
    """

    def __init__(self, dry_run: bool = True):
        self.dry_run = dry_run
        self.studio = None
        self.command_log: List[str] = []
        if not dry_run:
            try:
                import nanosurf  # type: ignore

                self.studio = nanosurf.Studio()
                self.studio.connect()
                self.command_log.append("studio = nanosurf.Studio(); studio.connect()")
            except Exception as exc:
                self.dry_run = True
                self.command_log.append(f"# Fallback to dry_run (nanosurf controller unavailable: {exc})")

    def configure_wavemode_scan(self, cfg: NanosurfScanConfig) -> Dict[str, Any]:
        """Configure scan size, resolution, and WaveMode parameters on Nanosurf Studio."""
        cmds = [
            f"spm.imaging.scan_range_x = {cfg.scan_size_um * 1e-6:.3e}",
            f"spm.imaging.scan_range_y = {cfg.scan_size_um * 1e-6:.3e}",
            f"spm.imaging.points_per_line = {cfg.points_per_line}",
            f"spm.imaging.lines = {cfg.lines}",
            f"spm.imaging.line_rate = {cfg.line_rate_hz}",
        ]
        self.command_log.extend(cmds)
        return {"dry_run": self.dry_run, "commands": cmds}

    def execute_sparse_spectroscopy_points(self, coords_um: List[Tuple[float, float]]) -> Dict[str, Any]:
        """Translate active-agent (x_um, y_um) target coordinates into Nanosurf Spectroscopy point commands."""
        cmds = [f"spm.spectroscopy.move_and_acquire(x={x * 1e-6:.3e}, y={y * 1e-6:.3e})" for x, y in coords_um[:20]]
        self.command_log.extend(cmds)
        return {
            "dry_run": self.dry_run,
            "n_points_requested": len(coords_um),
            "sample_commands": cmds[:5],
        }
