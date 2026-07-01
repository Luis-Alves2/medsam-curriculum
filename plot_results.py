import re
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

LOG_FILE = "logs/baseline_isic2018_2026_04_26_19_23_37/Log/2026-04-26-19-23_train.log"

epochs_loss = []
losses = []
epochs_val = []
ious = []
dices = []

with open(LOG_FILE, 'r') as f:
    for line in f:
        loss_match = re.search(r'Train loss: ([0-9.]+) \|\| @ epoch (\d+)', line)
        if loss_match:
            losses.append(float(loss_match.group(1)))
            epochs_loss.append(int(loss_match.group(2)))

        val_match = re.search(r'IOU: ([0-9.]+), DICE: ([0-9.]+) \|\| @ epoch (\d+)', line)
        if val_match:
            ious.append(float(val_match.group(1)))
            dices.append(float(val_match.group(2)))
            epochs_val.append(int(val_match.group(3)))

# --- Plot ---
plt.style.use('seaborn-v0_8-paper')
fig = plt.figure(figsize=(14, 5))
gs = gridspec.GridSpec(1, 2, figure=fig)

# Plot 1
ax1 = fig.add_subplot(gs[0])
ax1.plot(epochs_loss, losses, color='#E63946', linewidth=2)
ax1.set_xlabel('Epoch', fontsize=13)
ax1.set_ylabel('Training Loss', fontsize=13)
ax1.set_title('Training Loss Curve\nMed-SA Baseline — ISIC 2018', fontsize=13, fontweight='bold')
ax1.grid(True, alpha=0.3)
ax1.set_xlim(0, 99)

# Plot 2
ax2 = fig.add_subplot(gs[1])
ax2.plot(epochs_val, dices, color='#2196F3', linewidth=2, marker='o', markersize=4, label='Dice')
ax2.plot(epochs_val, ious,  color='#4CAF50', linewidth=2, marker='s', markersize=4, label='IoU')
ax2.axhline(y=max(dices), color='#2196F3', linestyle='--', alpha=0.4, label=f'Best Dice: {max(dices):.4f}')
ax2.axhline(y=max(ious),  color='#4CAF50', linestyle='--', alpha=0.4, label=f'Best IoU: {max(ious):.4f}')
ax2.set_xlabel('Epoch', fontsize=13)
ax2.set_ylabel('Score', fontsize=13)
ax2.set_title('Validation Metrics\nMed-SA Baseline — ISIC 2018', fontsize=13, fontweight='bold')
ax2.legend(fontsize=11)
ax2.grid(True, alpha=0.3)
ax2.set_ylim(0.5, 1.0)
ax2.set_xlim(0, 99)

plt.tight_layout()
plt.savefig('figures/baseline_isic2018_curves.png', dpi=300, bbox_inches='tight')
print("Saved to figures/baseline_isic2018_curves.png")
print(f"\nFinal Results:")
print(f"  Best Dice: {max(dices):.4f} @ epoch {epochs_val[dices.index(max(dices))]}")
print(f"  Best IoU:  {max(ious):.4f} @ epoch {epochs_val[ious.index(max(ious))]}")
print(f"  Final Dice: {dices[-1]:.4f}")
print(f"  Final IoU:  {ious[-1]:.4f}")
