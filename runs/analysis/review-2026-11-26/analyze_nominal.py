"""Contacts, command lead, DLS/policy overlap and paired differences from robust.py output.

Usage: python analyze_nominal.py CSV
"""

import csv
import sys

import numpy as np

rows = list(csv.DictReader(open(sys.argv[1])))
ctrls = list(dict.fromkeys(r["controller"] for r in rows))
by = {c: {int(r["id"]): r for r in rows if r["controller"] == c} for c in ctrls}
ids = sorted(by[ctrls[0]])


def flag(r, key):
    return r[key] == "True"


held = {c: np.array([flag(by[c][i], "held") for i in ids]) for c in ctrls}
mixed = np.array([flag(by[ctrls[0]][i], "mixed") for i in ids])
x = np.array([float(by[ctrls[0]][i]["target_x"]) for i in ids])
behind = (x < 0) & ~mixed
front = (x >= 0) & ~mixed

print("--- command lead |q_cmd - q| (rad): per-episode max, percentiles over episodes")
for c in ctrls:
    lead = np.array([float(by[c][i]["max_lead"]) for i in ids])
    print(f"{c:10s} median {np.median(lead):.3f}  p90 {np.percentile(lead, 90):.3f}  "
          f"p99 {np.percentile(lead, 99):.3f}  max {lead.max():.3f}  >0.15: {np.sum(lead > 0.15)}  "
          f">0.25: {np.sum(lead > 0.25)}")

print("--- contacts: episodes with any floor/self contact, and held among them")
for c in ctrls:
    touched = np.array([int(by[c][i]["floor_ticks"]) + int(by[c][i]["self_ticks"]) > 0 for i in ids])
    in_hold = np.array([int(by[c][i]["floor_hold_ticks"]) + int(by[c][i]["self_hold_ticks"]) > 0
                        for i in ids])
    print(f"{c:10s} touched {touched.sum():3d}  held&touched {np.sum(held[c] & touched):3d}  "
          f"held while in contact {np.sum(held[c] & in_hold):3d}")

print("--- overlap with tuned DLS (held)")
for c in ctrls[1:]:
    both = held["dls"] & held[c]
    only_dls = held["dls"] & ~held[c]
    only_pol = ~held["dls"] & held[c]
    neither = ~held["dls"] & ~held[c]
    union = held["dls"] | held[c]
    print(f"{c:10s} both {both.sum():3d}  only DLS {only_dls.sum():3d}  only policy "
          f"{only_pol.sum():3d}  neither {neither.sum():3d}  either (oracle switch) "
          f"{100 * union.mean():.1f}%  non-mixed either {100 * union[~mixed].mean():.1f}% "
          f"(DLS {100 * held['dls'][~mixed].mean():.1f}, pol {100 * held[c][~mixed].mean():.1f})")
    print(f"{'':10s} behind: both {both[behind].sum()} only DLS {only_dls[behind].sum()} only "
          f"policy {only_pol[behind].sum()} of {behind.sum()};  front: only DLS "
          f"{only_dls[front].sum()} only policy {only_pol[front].sum()} of {front.sum()}")

print("--- paired held differences (same problems): a - b, points, +- 95% (McNemar-style SE)")
pairs = [("v24", "v21"), ("v22_const", "v22_xl340"), ("v24", "v22_const"), ("dls", "v24")]
for a, b in pairs:
    if a in held and b in held:
        plus, minus = np.sum(held[a] & ~held[b]), np.sum(~held[a] & held[b])
        n = len(ids)
        diff = 100 * (plus - minus) / n
        se = 100 * np.sqrt(plus + minus - (plus - minus) ** 2 / n) / n
        print(f"{a:10s} - {b:10s} {diff:+5.1f} +- {1.96 * se:.1f}  (discordant {plus}+{minus})"
              f"   behind: {np.sum(held[a][behind])} vs {np.sum(held[b][behind])}")

print("--- held % by group (ceiling check)")
for c in ctrls:
    print(f"{c:10s} non-mixed {100 * held[c][~mixed].mean():.1f}  mixed {100 * held[c][mixed].mean():.1f}"
          f"  front-nonmixed {100 * held[c][front].mean():.1f}  behind-nonmixed "
          f"{100 * held[c][behind].mean():.1f}")

any_held = np.zeros(len(ids), bool)
for c in ctrls:
    any_held |= held[c]
print(f"held by at least one of {ctrls}: {100 * any_held.mean():.1f}% "
      f"(non-mixed {100 * any_held[~mixed].mean():.1f}%, mixed {100 * any_held[mixed].mean():.1f}%)")
