"""Regenerate minimal_patches.diff from current shared sources (read-only)."""
from pathlib import Path
import difflib

base = Path(__file__).resolve().parents[3]
out = Path(__file__).resolve().parent


def unified(rel: str, new_text: str) -> str:
    old = (base / rel).read_text().splitlines(keepends=True)
    new = new_text.splitlines(keepends=True)
    return "".join(difflib.unified_diff(old, new, fromfile="a/" + rel, tofile="b/" + rel))


s = (base / "analysis/crossing_analysis.py").read_text()
old1 = 'from src.io_utils import load_lambda_samples\n\n\ndef find_crossings'
new1 = '''from src.io_utils import load_lambda_samples


def _sample_rows(samples, mask=None) -> list[np.ndarray]:
    """Select and normalise rectangular or ragged per-point realization arrays."""
    if isinstance(samples, list):
        arr = np.asarray(samples, dtype=object)
    else:
        arr = samples
    if mask is not None:
        arr = arr[mask]
    return [np.asarray(row, dtype=float) for row in arr]


def find_crossings'''
assert old1 in s
s = s.replace(old1, new1, 1)
old2 = '        x1, s1 = data["x"][mask1], data["samples"][mask1]\n        x2, s2 = data["x"][mask2], data["samples"][mask2]'
new2 = ('        x1, s1 = data["x"][mask1], _sample_rows(data["samples"], mask1)\n'
        '        x2, s2 = data["x"][mask2], _sample_rows(data["samples"], mask2)')
assert old2 in s
s = s.replace(old2, new2, 1)
old2b = '        diff = s1.mean(axis=1) - s2.mean(axis=1)'
new2b = '        diff = np.array([a.mean() for a in s1]) - np.array([a.mean() for a in s2])'
assert old2b in s
s = s.replace(old2b, new2b, 1)
old3 = '''    s1 = data["samples"][data["M"] == m1]
    s2 = data["samples"][data["M"] == m2]
    n_real = s1.shape[1]
    d = []
    for samples in (s1, s2):
        idx = rng.integers(0, n_real, size=n_real)
        d.append(float(samples[i, idx].mean()))
    idx = rng.integers(0, n_real, size=n_real)
    d_next_1 = float(s1[i + 1, idx].mean())
    idx = rng.integers(0, n_real, size=n_real)
    d_next_2 = float(s2[i + 1, idx].mean())
    diff1, diff2 = d[0] - d[1], d_next_1 - d_next_2'''
new3 = '''    s1 = _sample_rows(data["samples"], data["M"] == m1)
    s2 = _sample_rows(data["samples"], data["M"] == m2)
    means = []
    for samples in (s1, s2):
        n_real = len(samples[i])
        idx = rng.integers(0, n_real, size=n_real)
        means.append(float(samples[i][idx].mean()))
    n1, n2 = len(s1[i + 1]), len(s2[i + 1])
    d_next_1 = float(s1[i + 1][rng.integers(0, n1, size=n1)].mean())
    d_next_2 = float(s2[i + 1][rng.integers(0, n2, size=n2)].mean())
    diff1, diff2 = means[0] - means[1], d_next_1 - d_next_2'''
assert old3 in s
s = s.replace(old3, new3, 1)

txt = ("# Minimal patch for crossing bootstrap with unequal realization counts.\n"
       "# Apply with: git apply docs/audits/review_hy4/minimal_patches.diff\n\n"
       + unified("analysis/crossing_analysis.py", s))
(out / "minimal_patches.diff").write_bytes(txt.encode("utf-8"))
print(txt)
