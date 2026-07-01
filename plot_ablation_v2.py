import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

isic = {
    'methods':  ['DCL Loss', 'DCL Sampling', 'DCL Full', 'DCL Sampling\n+ EMA'],
    'baseline_gdice': 0.8884,
    'baseline_hdice': 0.7491,
    'gdice': [0.8844, 0.8841, 0.8859, 0.8851],
    'hdice': [0.7422, 0.7424, 0.7451, 0.7385],
}
kvasir = {
    'methods':  ['DCL Loss', 'DCL Sampling', 'DCL Full'],
    'baseline_gdice': 0.8748,
    'baseline_hdice': 0.6626,
    'gdice': [0.8794, 0.8748, 0.8598],
    'hdice': [0.7165, 0.6663, 0.6249],
}
cvc = {
    'methods':  ['DCL Loss', 'DCL Sampling', 'DCL Full'],
    'baseline_gdice': 0.6849,
    'baseline_hdice': 0.3068,
    'gdice': [0.6595, 0.6587, 0.6354],
    'hdice': [0.3036, 0.3203, 0.2468],
}
busi = {
    'methods':  ['DCL Loss', 'DCL Sampling', 'DCL Full'],
    'baseline_gdice': 0.7193,
    'baseline_hdice': 0.3869,
    'gdice': [0.7018, 0.7068, 0.7039],
    'hdice': [0.3435, 0.3831, 0.3819],
}

def deltas(data):
    dg = [(v - data['baseline_gdice']) * 100 for v in data['gdice']]
    dh = [(v - data['baseline_hdice']) * 100 for v in data['hdice']]
    return dg, dh

isic_dg, isic_dh = deltas(isic)
kvas_dg, kvas_dh = deltas(kvasir)
cvc_dg,  cvc_dh  = deltas(cvc)
busi_dg, busi_dh = deltas(busi)

fig, axes = plt.subplots(1, 4, figsize=(14, 3.2))

BAR_W   = 0.35
COLOR_G = '#2c2c2a'
COLOR_H = '#888780'
HATCH_H = '//'

def plot_panel(ax, data, dg, dh, title):
    x = np.arange(len(data['methods']))
    bars_g = ax.bar(x - BAR_W/2, dg, BAR_W,
                    color=COLOR_G, label='ΔG-Dice')
    bars_h = ax.bar(x + BAR_W/2, dh, BAR_W,
                    color=COLOR_H, hatch=HATCH_H,
                    edgecolor='#444441', linewidth=0.6,
                    label='ΔH-Dice')

    ax.axhline(0, color='black', linewidth=0.8, linestyle='-')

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

plot_panel(axes[0], isic,   isic_dg, isic_dh, 'ISIC 2018')
plot_panel(axes[1], kvasir, kvas_dg, kvas_dh, 'Kvasir-SEG')
plot_panel(axes[2], cvc,    cvc_dg,  cvc_dh,  'CVC-ClinicDB')
plot_panel(axes[3], busi,   busi_dg, busi_dh, 'BUSI')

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
