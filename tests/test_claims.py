"""Numbers quoted in the paper are computed from the committed result files (scripts/paper_numbers.py).

The unit tests run on a small synthetic CSV. The last test recomputes every row of paper/claims.csv and
checks it against paper/numbers.tex, so a changed result file breaks the build until the text is regenerated.
"""
import pathlib
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import paper_numbers as pn  # noqa: E402

CSV = "rule,alpha,d,certified,sig,kept\nltt,0.01,3,1,0,0.5\nltt,0.01,5,1,0,0.7\nltt,0.1,3,0,,\nraw,0.01,3,1,1,0.4\nraw,0.01,5,1,0,0.6\n"


@pytest.fixture
def results(tmp_path):
    (tmp_path / "toy.csv").write_text(CSV)
    return tmp_path


def claim(**kw):
    row = {"macro": "x", "source": "toy.csv", "query": "", "column": "", "agg": "count", "by": "",
           "scale": "", "fmt": "{}", "note": ""}
    row.update(kw)
    return row


def test_count_with_query(results):
    assert pn.compute(claim(query="rule == 'ltt' and certified == 1"), results) == "2"


def test_count_may_be_zero(results):
    assert pn.compute(claim(query="rule == 'ltt' and sig == 1"), results) == "0"


def test_mean_with_scale_and_format(results):
    row = claim(query="rule == 'raw'", column="sig", agg="mean", scale="100", fmt="{:.1f}")
    assert pn.compute(row, results) == "50.0"


def test_group_reduction(results):
    row = claim(query="certified == 1", column="kept", agg="max:mean", by="rule", fmt="{:.2f}")
    assert pn.compute(row, results) == "0.60"


def test_nunique(results):
    assert pn.compute(claim(column="d", agg="nunique"), results) == "2"


def test_empty_selection_is_an_error_except_for_counts(results):
    with pytest.raises(ValueError):
        pn.compute(claim(query="rule == 'none'", column="kept", agg="mean"), results)


def test_unknown_aggregation_is_an_error(results):
    with pytest.raises(ValueError):
        pn.compute(claim(column="kept", agg="mode"), results)


def test_macro_names_are_letters_only():
    with pytest.raises(ValueError):
        pn.check_names([claim(macro="ltCert1")])
    pn.check_names([claim(macro="ltCertA")])


def test_write_then_check_round_trip(results, tmp_path):
    rows = [claim(macro="nRules", column="rule", agg="nunique")]
    out = tmp_path / "numbers.tex"
    pn.write(rows, results, out)
    assert "\\newcommand{\\nRules}{2}" in out.read_text()
    assert pn.check(rows, results, out) == []
    (results / "toy.csv").write_text(CSV + "sgr,0.01,3,1,0,0.5\n")
    assert pn.check(rows, results, out) == ["nRules: file has 2, results give 3"]


def test_paper_numbers_match_results():
    claims, numbers = REPO / "paper" / "claims.csv", REPO / "paper" / "numbers.tex"
    if not claims.exists():
        pytest.skip("paper/claims.csv not written yet")
    rows = pn.load(claims)
    pn.check_names(rows)
    assert pn.check(rows, REPO / "results", numbers) == []


def test_scale_may_be_a_fraction(results):
    row = claim(query="rule == 'ltt' and certified == 1", column="kept", agg="mean", scale="1/4", fmt="{:.2f}")
    assert pn.compute(row, results) == "0.15"
