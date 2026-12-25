"""
McNemar's test for every pair of models (Section 4.5 and 5.1 of the paper).

It reads the pair counts in error_summary.txt (written by error_analysis.py) and
tests whether two models differ in their number of errors on the same test reviews.
Only the reviews where exactly one of the two models was wrong are used.

    chi2 = (|b - c| - 1)^2 / (b + c)      (with continuity correction, 1 degree of freedom)

b = only the first model was wrong, c = only the second model was wrong.

Run it in the same folder as error_summary.txt:   python mcnemar_test.py
It needs no extra packages.
"""
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUMMARY = HERE / "error_summary.txt"
OUTPUT = HERE / "mcnemar_results.txt"

PAIR = re.compile(r"^\s*(.+?) vs (.+?): both wrong (\d+), only .+? wrong (\d+), only .+? wrong (\d+)", re.M)


def mcnemar(b, c):
    """Return chi-squared and the p-value for the two one-sided error counts."""
    if b + c == 0:
        return 0.0, 1.0
    chi2 = max(abs(b - c) - 1, 0) ** 2 / (b + c)
    p = math.erfc(math.sqrt(chi2 / 2))        # chi-squared p-value for 1 degree of freedom
    return chi2, p


def main():
    pairs = PAIR.findall(SUMMARY.read_text(encoding="utf-8"))
    if not pairs:
        raise SystemExit(f"No model pairs found in {SUMMARY.name}. Run error_analysis.py first.")
    lines = ["McNemar's test with continuity correction", ""]
    for first, second, _both, b, c in pairs:
        b, c = int(b), int(c)
        chi2, p = mcnemar(b, c)
        p_text = "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
        lines.append(f"{first} vs {second}: only {first} wrong {b}, only {second} wrong {c}, "
                     f"chi2 = {chi2:.1f}, {p_text}")
    text = "\n".join(lines)
    print(text)
    OUTPUT.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
