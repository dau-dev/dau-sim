"""Canonical cocotb-on-Verilator launcher.

One flag set for every functional cocotb bench: consumers build and run
through this function instead of each carrying its own
``cocotb_tools.runner`` invocation, so compile behavior cannot drift
between test suites (the same rule the SV benches follow through
``run_verilator_testbench``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .verilator import VERILATOR_COMMANDS, find_verilator

DEFAULT_BUILD_ARGS = ("--timing", "-Wno-fatal")


class CocotbRunnerUnavailableError(RuntimeError):
    pass


def _verilator_runner():
    """cocotb's Verilator runner, finding verilator under either of the
    names it is installed under. cocotb itself looks for ``verilator``
    alone."""
    try:
        from cocotb_tools.runner import Verilator
    except ImportError as exc:  # pragma: no cover - environment-dependent
        raise CocotbRunnerUnavailableError("cocotb runner not installed (pip install cocotb)") from exc

    class Runner(Verilator):
        def _simulator_in_path_build_only(self) -> None:
            executable = find_verilator()
            if executable is None:
                raise SystemExit(f"ERROR: verilator executable not found under any of {', '.join(VERILATOR_COMMANDS)}")
            self.executable = executable

    return Runner()


def run_cocotb_testbench(
    *,
    sources: Sequence[Path | str],
    hdl_toplevel: str,
    test_module: str,
    build_dir: Path | str,
    results_xml: Path | str | None = None,
    build_args: Sequence[str] = DEFAULT_BUILD_ARGS,
    parameters: Mapping[str, object] | None = None,
    always: bool = True,
    waves: bool = False,
    testcase: str | None = None,
) -> Path:
    """Build the sources with Verilator and run the cocotb test module
    against ``hdl_toplevel``. Returns the results XML path, which records
    each test's outcome. The cocotb runner raises on a failing test only
    when it runs under pytest, so a caller elsewhere reads the results.

    ``waves`` records a waveform into ``build_dir`` as ``dump.vcd``, which the
    simulation run writes (Verilator under cocotb 2 traces to VCD).
    ``testcase`` runs only the test function of that name."""
    runner = _verilator_runner()

    if not hdl_toplevel:
        raise ValueError("hdl_toplevel must be non-empty")
    source_paths = tuple(Path(source) for source in sources)
    if not source_paths:
        raise ValueError("at least one HDL source is required")
    for source_path in source_paths:
        if not source_path.is_file():
            raise FileNotFoundError(source_path)

    build_root = Path(build_dir)
    results_path = Path(results_xml) if results_xml is not None else build_root.parent / f"{hdl_toplevel}-cocotb-results.xml"

    # Verilator does not search an including file's own directory, so a source
    # that includes a header sitting beside it fails to compile unless the
    # directory is passed explicitly. Every directory that contributes a source
    # is an include path: that is what a caller listing those sources means,
    # and it lets a header be added to a core without every bench that compiles
    # the core learning that headers exist.
    include_dirs = sorted({source_path.parent for source_path in source_paths})

    build_kwargs: dict[str, Any] = {"parameters": dict(parameters)} if parameters else {}
    runner.build(
        sources=source_paths,
        hdl_toplevel=hdl_toplevel,
        build_dir=build_root,
        always=always,
        build_args=tuple(build_args),
        includes=include_dirs,
        waves=waves,
        **build_kwargs,
    )
    runner.test(
        hdl_toplevel=hdl_toplevel,
        test_module=test_module,
        build_dir=build_root,
        results_xml=str(results_path),
        waves=waves,
        testcase=testcase,
    )
    return results_path
