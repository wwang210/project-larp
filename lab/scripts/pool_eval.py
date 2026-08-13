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

# filename -> policy label
files = {"final42.log": "seed42", "final43.log": "seed43", "final44.log": "seed44"}
rows = []
base = sys.argv[1]
for fn, pol in files.items():
    for line in open(f"{base}/{fn}"):
        m = re.match(r"\s*(\d{4})\s+(-?\d+\.\d)\s+(-?\d+\.\d)\s+([+-]\d+\.\d)\s+(\d+)\s+(\d+)", line)
        if m:
            _, u, t, d, mu, mt = m.groups()
            rows.append((pol, float(d), int(mt) - int(mu)))

def report(name, v):
    m = st.mean(v); s = st.stdev(v); t = m / (s / math.sqrt(len(v)))
    print(f"{name:<26} n={len(v):>2}  mean {m:>+7.1f}  sd {s:>5.1f}  "
          f"t={t:>5.2f}  p={p_two(t, len(v)-1):.4f}  pos {sum(1 for x in v if x>0)}/{len(v)}")

print("=== POOLED (all 3 policies, 18 pairs) ===")
report("reward delta", [r[1] for r in rows])
report("movement delta", [r[2] for r in rows])
print("\n=== per policy, reward ===")
for pol in ("seed42", "seed43", "seed44"):
    report(pol, [r[1] for r in rows if r[0] == pol])
print("\n=== per policy, movement ===")
for pol in ("seed42", "seed43", "seed44"):
    report(pol, [r[2] for r in rows if r[0] == pol])
