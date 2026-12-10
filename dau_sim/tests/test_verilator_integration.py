from __future__ import annotations

from pathlib import Path

import pytest

from dau_sim.integrations.verilator import VerilatorUnavailableError, find_verilator, run_verilator_testbench

_SV_DIR = Path(__file__).parent / "sv"


def test_verilator_helper_reports_missing_tool(tmp_path: Path) -> None:
    with pytest.raises(VerilatorUnavailableError, match="verilator executable not found"):
        run_verilator_testbench(sources=(), top_module="missing_tool_tb", work_dir=tmp_path, verilator="definitely-not-verilator")


def _command(directory: Path, name: str) -> Path:
    path = directory / name
    path.write_text("#!/bin/sh\n")
    path.chmod(0o755)
    return path


def test_verilator_is_found_under_either_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The `verilator` wheel installs its command as `verilator-cli`. An
    installed `verilator` is preferred when both are there."""
    monkeypatch.setenv("PATH", str(tmp_path))
    assert find_verilator() is None
    with pytest.raises(VerilatorUnavailableError, match="verilator executable not found: verilator or verilator-cli"):
        run_verilator_testbench(sources=(), top_module="missing_tool_tb", work_dir=tmp_path)
    wheel = _command(tmp_path, "verilator-cli")
    assert find_verilator() == str(wheel)
    installed = _command(tmp_path, "verilator")
    assert find_verilator() == str(installed)


@pytest.mark.skipif(find_verilator() is None, reason="verilator not found")
def test_ready_valid_sum_systemverilog_testbench_runs_under_verilator(tmp_path: Path) -> None:
    result = run_verilator_testbench(
        sources=(
            _SV_DIR / "ready_valid_sum.sv",
            _SV_DIR / "ready_valid_sum_tb.sv",
        ),
        top_module="ready_valid_sum_tb",
        work_dir=tmp_path,
    )

    assert "READY_VALID_SUM_TB_OK" in result.stdout
