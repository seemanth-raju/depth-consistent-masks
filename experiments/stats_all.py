"""stats_all.py - mean, sample std and 95% CI (t-distribution, n seeds) for every per-seed line in the eval outputs,
plus Welch p vs a reference tag. Usage: python stats_all.py [--csv out.csv] FILE [REF_TAG] ...  -> markdown on stdout (+ per-seed CSV)."""
import re, sys, statistics as st, warnings
warnings.filterwarnings("ignore")
from scipy import stats
LINE = re.compile(r"^(?:[AB] )?(\S+)\s+s(\d+)\s*\|(.*)$")
NUM = re.compile(r"^(.*?)\s+([-+]?\d*\.\d+|\d+)\s*(?:m)?$")
def parse(path):
    res = {}
    for line in open(path, errors="replace"):
        m = LINE.match(line.strip())
        if not m:
            continue
        tag, seed, rest = m.group(1), int(m.group(2)), m.group(3)
        for part in rest.split("|"):
            for sub in part.split(","):
                n = NUM.match(sub.strip().rstrip("%"))
                if n:
                    res.setdefault(tag, {}).setdefault(n.group(1).strip(), {})[seed] = float(n.group(2))
    return res
args = sys.argv[1:]
CSV = None
if "--csv" in args:
    i = args.index("--csv"); CSV = open(args[i + 1], "w"); CSV.write("file,model,metric,seed,value\n"); del args[i:i + 2]
i = 0
while i < len(args):
    path = args[i]; ref = args[i + 1] if i + 1 < len(args) and not args[i + 1].endswith(".txt") else None
    i += 2 if ref else 1
    res = parse(path)
    if CSV:
        for tag_, metrics_ in res.items():
            for k_, by_ in metrics_.items():
                for sd_, val_ in sorted(by_.items()):
                    CSV.write(f"{path.split('/')[-1]},{tag_},{k_},{sd_},{val_}\n")
    print(f"\n## {path}" + (f"  (p vs {ref})" if ref else ""))
    for tag, metrics in res.items():
        print(f"\n**{tag}**")
        for k, by in metrics.items():
            v = [by[s] for s in sorted(by)]
            if len(v) < 2:
                continue
            mu, sd = st.mean(v), st.stdev(v)
            h = stats.t.ppf(0.975, len(v) - 1) * sd / len(v) ** 0.5
            line = f"- {k}: {mu:.4f} ± {sd:.4f} (n={len(v)}, 95% CI [{mu - h:.4f}, {mu + h:.4f}])"
            if ref and tag != ref and ref in res and k in res[ref]:
                r = [res[ref][k][s] for s in sorted(res[ref][k])]
                if len(r) >= 2:
                    line += f", p={stats.ttest_ind(v, r, equal_var=False).pvalue:.2g}"
                    # Welch 95% CI of the difference (method - reference), absolute and relative to the reference mean
                    va, vb, na, nb = st.variance(v), st.variance(r), len(v), len(r)
                    se = (va / na + vb / nb) ** 0.5
                    df = se ** 4 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1)) if se > 0 else 1
                    dm, mr = mu - st.mean(r), st.mean(r)
                    hd = stats.t.ppf(0.975, df) * se
                    line += f", diff {dm:+.4f} [{dm - hd:+.4f}, {dm + hd:+.4f}] = {100 * dm / mr:+.1f}% [{100 * (dm - hd) / mr:+.1f}, {100 * (dm + hd) / mr:+.1f}]%"
            print(line)
