import sys, re, statistics as st, math

def p_two(t, df):
    if df <= 0:
        return float("nan")
    t = abs(t)
    c = math.gamma((df + 1) / 2) / (math.sqrt(df * math.pi) * math.gamma(df / 2))
    f = lambda x: c * (1 + x * x / df) ** (-(df + 1) / 2)
    n = 60000; hi = t + 60.0; h = (hi - t) / n
    s = 0.5 * (f(t) + f(hi))
    for i in range(1, n):
        s += f(t + i * h)
    return 2 * s * h

rows = []
for fn in sys.argv[1:]:
    pol = "seed42" if fn.split("/")[-1].startswith(("final42", "evL42")) else "seed43"
    for line in open(fn):
        m = re.match(r"\s*(\d{4})\s+(-?\d+\.\d)\s+(-?\d+\.\d)\s+([+-]\d+\.\d)\s+(\d+)\s+(\d+)", line)
        if m:
            _, u, t, d, mu, mt = m.groups()
            rows.append((pol, float(u), float(t), float(d), int(mu), int(mt)))

print(f"{'pol':<8}{'untr':>8}{'trained':>9}{'r_delta':>9}{'mv_un':>7}{'mv_tr':>7}{'mv_d':>7}")
for pol, u, t, d, mu, mt in rows:
    print(f"{pol:<8}{u:>8.1f}{t:>9.1f}{d:>+9.1f}{mu:>7}{mt:>7}{mt-mu:>+7}")

rd = [r[3] for r in rows]
md = [r[5] - r[4] for r in rows]
print()

def report(name, v):
    m = st.mean(v); s = st.stdev(v); t = m / (s / math.sqrt(len(v)))
    print(f"{name}: n={len(v)} mean {m:+.1f} sd {s:.1f} t={t:.2f} df={len(v)-1} "
          f"p={p_two(t, len(v)-1):.4f} positive {sum(1 for x in v if x > 0)}/{len(v)}")

report("reward delta (pooled)", rd)
report("MOVEMENT delta (pooled)", md)
for pol in ("seed42", "seed43"):
    report(f"  reward {pol}", [r[3] for r in rows if r[0] == pol])
