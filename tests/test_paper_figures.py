"""The paper's figures (consulttrace.report.paper_figures): drawn at the paper's text width with no text under 8 pt, no title
inside the image, nothing clipped, the primaries labelled P1-P3 (never a star), and no result line from a dry run. The
figures are drawn from the repository's own result files in memory; nothing is written."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402

from consulttrace.report import final_figures as F  # noqa: E402
from consulttrace.report import paper_figures as PF  # noqa: E402


@pytest.fixture(scope="module")
def inp():
    return F.Inputs()


@pytest.mark.parametrize("name", list(PF.DRAW))
def test_paper_figures_are_paper_sized_readable_and_untitled(inp, name):
    fig = PF.DRAW[name](inp)
    if fig is None:
        pytest.skip(f"{name}: inputs missing")
    try:
        texts = PF.texts(fig)
        assert abs(fig.get_figwidth() - PF.WIDTH) < 1e-6
        assert texts and min(t.get_fontsize() for t in texts) >= PF.SMALL >= 8
        assert not PF.titles(fig)
        assert not PF.outside(fig)
        assert not [t.get_text() for t in texts if "★" in t.get_text()]
    finally:
        plt.close(fig)


def test_primaries_are_labelled_p1_to_p3(inp):
    fig = PF.draw_primary_forest(inp)
    if fig is None:
        pytest.skip("no registered primaries")
    try:
        labels = [t.get_text() for t in fig.axes[0].get_yticklabels() if t.get_text()]
        assert [lab[:2] for lab in labels] == [p["id"] for p in inp.primaries() if p.get("id") in PF.P_LABEL]
    finally:
        plt.close(fig)


def test_no_result_line_from_a_dry_run():
    dry = F.Inputs(analysis=F.REL["dry"])
    if dry.fa is None:
        pytest.skip("no dev dry run")
    assert dry.dry_run and PF._headline(dry) is None
