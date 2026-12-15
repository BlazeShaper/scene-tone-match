# README ilerleme grafigi: ayni karelerde iki surum, "bes ayar birden dogru"
import json, sys
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from decimal import Decimal, ROUND_HALF_UP
def r1(x): return str(Decimal(repr(round(x, 6))).quantize(Decimal('0.1'), ROUND_HALF_UP))
out = sys.argv[1]; t6 = json.load(open(sys.argv[2], encoding='utf-8')); t7 = json.load(open(sys.argv[3], encoding='utf-8')); v4t7 = float(sys.argv[4]); t8 = json.load(open(sys.argv[5], encoding='utf-8')); t9 = json.load(open(sys.argv[6], encoding='utf-8'))
rows = [  # (etiket, onceki ad, onceki, yeni ad, yeni)
    ('Test 3: catacomb, greenhouse\n120 frames', 'v2', 64.2, 'v3', 69.2),
    ('Test 4: desert ruins, sewer\n160 frames', 'v3', 67.5, 'v4', 75.6),
    ('Test 5: factory, swamp\n160 frames', 'v4', 70.6, 'v5', 71.9),
    ('Test 6: factory, swamp, new frames\nrounded design fixed, 160 frames', 'v4', 100 * t6['v4_paket']['hepsi']['tam'], 'v6', 100 * t6['v6']['hepsi']['tam']),
    ('Test 7: archive, canyon\n160 frames', 'v4', v4t7, 'v6b', 100 * t7['v6b']['hepsi']['tam']),
    ('Test 8: mushroom forest, temple court\nclassic design faceted, 160 frames', 'v6b', 100 * t8['v6b_paket']['hepsi']['tam'], 'v8', 100 * t8['v8']['hepsi']['tam']),
    ('Test 9: ice cave, rocky coast\nfacets kept under cel/ink, 160 frames', 'v8', 100 * t9['v8_paket']['hepsi']['tam'], 'v9', 100 * t9['v9']['hepsi']['tam']),
]
TXT, TXT2, GRID, OLD, NEW = '#191919', '#666666', '#e6e6e6', '#9c9c9c', '#257de0'
plt.rcParams.update({'font.family': 'Segoe UI', 'font.size': 11})
fig, ax = plt.subplots(figsize=(9.4, 5.9), dpi=150)
fig.patch.set_facecolor('white')
for i, (lab, a, va, b, vb) in enumerate(rows):
    y = len(rows) - 1 - i
    ax.plot([va, vb], [y, y], color=OLD, lw=2, zorder=1, solid_capstyle='round')
    ax.scatter([va], [y], s=90, color=OLD, edgecolor='white', linewidth=2, zorder=2)
    ax.scatter([vb], [y], s=90, color=NEW, edgecolor='white', linewidth=2, zorder=3)
    lo, hi = (va, vb) if va <= vb else (vb, va)
    ax.text(lo - 1.0, y, f'{a if va <= vb else b} {r1(lo)}', ha='right', va='center', color=TXT2, fontsize=10)
    ax.text(hi + 1.0, y, f'{b if va <= vb else a} {r1(hi)}', ha='left', va='center', color=TXT, fontsize=10, fontweight='bold')
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1], color=TXT, fontsize=10)
ax.set_xlim(55, 90); ax.set_xticks(range(55, 91, 5)); ax.set_xticklabels([f'{x} %' for x in range(55, 91, 5)], color=TXT2, fontsize=9)
ax.grid(axis='x', color=GRID, lw=1); ax.set_axisbelow(True)
for s in ax.spines.values(): s.set_visible(False)
ax.tick_params(length=0)
ax.set_ylim(-.6, len(rows) - .4)
ax.set_title('All five settings correct on one frame, unseen worlds', loc='left', color=TXT, fontsize=13, fontweight='bold', pad=26)
ax.text(0, 1.035, 'Each row: two versions scored on exactly the same frames', transform=ax.transAxes, color=TXT2, fontsize=10)
h1 = plt.Line2D([], [], marker='o', ls='', color=OLD, markersize=8, label='earlier version')
h2 = plt.Line2D([], [], marker='o', ls='', color=NEW, markersize=8, label='newer version')
ax.legend(handles=[h1, h2], loc='lower right', frameon=False, fontsize=9.5, labelcolor=TXT2, ncols=2, bbox_to_anchor=(1, 1.0))
fig.tight_layout(); fig.savefig(out, facecolor='white'); print('ok')
