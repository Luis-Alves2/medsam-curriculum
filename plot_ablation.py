import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

isic = {
    'methods':  ['DCL Loss', 'DCL Sampling', 'DCL Full', 'DCL Sampling\n+ EMA'],
    'baseline_gdice': 0.8879,
    'baseline_hdice': 0.7506,
    'gdice': [0.8850, 0.8877, 0.8876, 0.8856],
    'hdice': [0.7434, 0.7434, 0.7453, 0.7415],
}

kvasir = {
    'methods':  ['DCL Loss', 'DCL Sampling', 'DCL Full'],
    'baseline_gdice': 0.8766,
    'baseline_hdice': 0.6635,
    'gdice': [0.8843, 0.8753, 0.8629],
    'hdice': [0.7214, 0.6696, 0.6301],
}

def deltas(data):
    dg = [(v - data['baseline_gdice']) * 100 for v in data['gdice']]
    dh = [(v - data['baseline_hdice']) * 100 for v in data['hdice']]
    return dg, dh

isic_dg,  isic_dh  = deltas(isic)
kvas_dg,  kvas_dh  = deltas(kvasir)

fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.2))  # 7.16in = IEEE textwidth

BAR_W   = 0.35
COLOR_G = '#2c2c2a'   # dark gray — G-Dice
COLOR_H = '#888780'   # mid gray  — H-Dice
HATCH_H = '//'        # hatch pattern for H-Dice bars

def plot_panel(ax, data, dg, dh, title):
    x = np.arange(len(data['methods']))

    bars_g = ax.bar(x - BAR_W/2, dg, BAR_W,
                    color=COLOR_G, label='ΔG-Dice')
    bars_h = ax.bar(x + BAR_W/2, dh, BAR_W,
                    color=COLOR_H, hatch=HATCH_H,
                    edgecolor='#444441', linewidth=0.6,
                    label='ΔH-Dice')

    # Zero baseline reference line
    ax.axhline(0, color='black', linewidth=0.8, linestyle='-')

    # Value labels on bars
    for bar in list(bars_g) + list(bars_h):
        h = bar.get_height()
        va = 'bottom' if h >= 0 else 'top'
        offset = 0.05 if h >= 0 else -0.05
        ax.text(bar.get_x() + bar.get_width() / 2,
                h + offset,
                f'{h:+.2f}',
                ha='center', va=va,
                fontsize=6.5, color='#2c2c2a')

    ax.set_title(title, fontsize=9, fontweight='normal', pad=6)
    ax.set_xticks(x)
    ax.set_xticklabels(data['methods'], fontsize=7.5)
    ax.set_ylabel('Δ pp vs. baseline', fontsize=8)
    ax.tick_params(axis='y', labelsize=7.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(0.6)
    ax.spines['bottom'].set_linewidth(0.6)
    ax.grid(axis='y', linewidth=0.4, color='#d3d1c7', linestyle='--')
    ax.set_axisbelow(True)

plot_panel(axes[0], isic,   isic_dg,  isic_dh,  'ISIC 2018')
plot_panel(axes[1], kvasir, kvas_dg,  kvas_dh,  'Kvasir-SEG')

# Shared legend
patch_g = mpatches.Patch(color=COLOR_G, label='ΔG-Dice (global)')
patch_h = mpatches.Patch(facecolor=COLOR_H, hatch=HATCH_H,
                          edgecolor='#444441', linewidth=0.6,
                          label='ΔH-Dice (hard quartile)')
fig.legend(handles=[patch_g, patch_h],
           loc='lower center', ncol=2,
           fontsize=8, frameon=False,
           bbox_to_anchor=(0.5, -0.04))

fig.suptitle('Variação de desempenho relativa ao baseline (pp)',
             fontsize=9, y=1.01)

plt.tight_layout()
plt.savefig('ablation_delta.png', dpi=300, bbox_inches='tight',
            facecolor='white')
print("Saved: ablation_delta.png")
