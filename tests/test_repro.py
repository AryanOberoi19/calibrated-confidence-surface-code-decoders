"""Comparison of regenerated result files with the committed ones (reproducibility check).

Integers (counts, certified flags, denominators) must match exactly; floats may differ by platform noise
(relative 1e-3) or by one unit in the last printed digit; any change in the text around the numbers is a
difference.
"""
from qeccal.repro import compare_text


def status(a, b):
    return compare_text(a, b)[0]


def test_identical():
    assert status("rule,n\nltt,28\n", "rule,n\nltt,28\n") == "identical"


def test_float_noise_is_within_tolerance():
    assert status("ece,0.0123456789\n", "ece,0.0123456901\n") == "tolerance"


def test_last_printed_digit_may_flip():
    assert status("| patch | 9.1% |", "| patch | 9.2% |") == "tolerance"
    assert status("p = 1.2e-05", "p = 1.3e-05") == "tolerance"


def test_real_float_change_is_different():
    assert status("ece,0.0123\n", "ece,0.0150\n") == "different"
    assert status("p = 1.2e-05", "p = 1.6e-05") == "different"


def test_integers_must_match_exactly():
    assert status("26/28 exceed", "25/28 exceed") == "different"
    assert status("certified,1\n", "certified,0\n") == "different"


def test_text_around_numbers_must_match():
    assert status("ltt,28\n", "sgr,28\n") == "different"


def test_line_count_must_match():
    assert status("a,1\nb,2\n", "a,1\n") == "different"


def test_detail_names_the_first_difference():
    st, detail = compare_text("x\ny,1\n", "x\ny,2\n")
    assert st == "different" and "line 2" in detail


def test_missing_file_and_images():
    from qeccal.repro import compare_file
    assert compare_file("results/a.csv", b"x,1\n", None)[0] == "missing"
    assert compare_file("results/a.png", b"\x89PNG old", b"\x89PNG new")[0] == "image"
    assert compare_file("results/a.md", b"n = 3\n", b"n = 3\n")[0] == "identical"
