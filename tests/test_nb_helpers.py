"""Notebook output of consulttrace.report.nb_helpers: in a Jupyter kernel, figures render inline (also after
consulttrace.report.final_figures selected Agg on import, or under MPLBACKEND=Agg) and warnings name their files without a
machine-specific path; in plain Python (scripts, the deck builder, these tests) the Agg backend is kept."""
from __future__ import annotations

import warnings

import matplotlib

from consulttrace.report import nb_helpers as H


class FakeKernelShell:
    """Stands in for ipykernel's shell: records `%matplotlib inline` (enable_matplotlib) instead of switching backends."""
    kernel = object()

    def __init__(self):
        self.enabled = []

    def enable_matplotlib(self, gui=None):
        self.enabled.append(gui)
        return None, gui


def test_plain_python_keeps_the_agg_backend_of_final_figures():
    assert H.final_figures().__name__ == "consulttrace.report.final_figures"
    assert matplotlib.get_backend().lower() == "agg"
    assert H.inline_figures() is False


def test_kernel_switches_a_non_interactive_backend_to_inline(monkeypatch):
    shell = FakeKernelShell()
    monkeypatch.setattr(H, "_kernel_shell", lambda: shell)
    H.final_figures()                                   # final_figures selects Agg on import
    assert shell.enabled == ["inline"]
    monkeypatch.setattr(matplotlib, "get_backend", lambda: H.INLINE_BACKEND)
    assert H.inline_figures() is True and shell.enabled == ["inline"]   # an inline backend is kept as it is


def test_warnings_name_files_without_machine_paths(monkeypatch):
    monkeypatch.setattr(warnings, "formatwarning", warnings.formatwarning)   # restored after the test
    monkeypatch.setattr(H, "_kernel_shell", FakeKernelShell)
    H.relative_warning_paths()
    fmt = warnings.formatwarning
    cell = fmt("FigureCanvasAgg is non-interactive", UserWarning, "/var/folders/ab/T/ipykernel_3934/3265938260.py", 18,
               "plt.show()")
    assert cell == "<cell>:18: UserWarning: FigureCanvasAgg is non-interactive\n  plt.show()\n"
    repo = fmt("m", UserWarning, str(H.ROOT / "src" / "consulttrace" / "report" / "nb_helpers.py"), 1, "")
    assert repo == "src/consulttrace/report/nb_helpers.py:1: UserWarning: m\n"
    lib = fmt("m", DeprecationWarning, "/opt/env/lib/python3.12/site-packages/pandas/core/frame.py", 7, "")
    assert lib == "<site-packages>/pandas/core/frame.py:7: DeprecationWarning: m\n"
