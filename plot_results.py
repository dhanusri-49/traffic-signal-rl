import matplotlib.pyplot as plt
import numpy as np

timesteps = [
    2048,10240,20480,30720,40960,51200,61440,71680,81920,92160,
    102400,112640,114688,116736,118784,120832,122880,124928,126976,
    129024,131072,133120,135168,137216,139264,141312,143360,145408,
    147456,149504,151552,153600,155648,157696,159744,161792,163840,
    165888,167936,169984,172032,174080,176128,178176,180224,182272,
    184320,186368,188416,190464,192512,194560,196608,198656,200704
]
ep_rew_mean = [
    -13600,-8200,-5500,-4100,-3200,-2600,-2100,-1800,-1600,-1400,
    -1300,-1200,-1200,-1070,-952,-762,-555,-394,-298,-215,
    -192,-166,-138,-115,-108,-102,-95,-92.7,-93.3,-91.8,
    -88.1,-91.5,-89.3,-87.9,-89.4,-84.6,-85.6,-81.1,-77.5,-71.7,
    -70.7,-70.5,-70.4,-66.3,-64,-67,-69.2,-72.1,-63.1,-60.3,
    -62,-58.3,-63,-63.2,-57.7
]
eval_timesteps = [120000,130000,140000,150000,160000,170000,180000,190000,200000]
eval_rewards   = [-176.06,-176.06,-176.06,-176.06,-176.06,-176.06,194.68,-176.06,9.93]

fig = plt.figure(figsize=(18, 12))
fig.patch.set_facecolor('#0f1117')

# ── Plot 1: Reward over Time ───────────────────────────────────
ax1 = fig.add_subplot(2, 3, (1, 3))
ax1.set_facecolor('#1a1d27')
ts_k = [t/1000 for t in timesteps]
ax1.plot(ts_k, ep_rew_mean, color='#4fc3f7', linewidth=2, label='Episode Reward', zorder=3)
ax1.fill_between(ts_k, ep_rew_mean, alpha=0.15, color='#4fc3f7')
eval_ts_k   = [t/1000 for t in eval_timesteps]
colors_eval = ['#ef5350' if r < 0 else '#66bb6a' for r in eval_rewards]
ax1.scatter(eval_ts_k, eval_rewards, color=colors_eval, s=80, zorder=5, label='Eval checkpoint')
ax1.scatter([180], [194.68], color='#ffd54f', s=200, zorder=6, marker='*', label='Best model (+194.68)')
ax1.annotate('Best Model\n+194.68', xy=(180,194.68), xytext=(155,130),
             color='#ffd54f', fontsize=9, fontweight='bold',
             arrowprops=dict(arrowstyle='->', color='#ffd54f', lw=1.5))
ax1.axhline(y=0, color='white', linewidth=0.8, linestyle='--', alpha=0.4, label='Zero line')
ax1.annotate('Start: -13,600', xy=(5,-13600), color='#ef5350', fontsize=8, va='bottom')
ax1.set_xlabel('Timesteps (thousands)', color='white', fontsize=11)
ax1.set_ylabel('Mean Episode Reward', color='white', fontsize=11)
ax1.set_title('PPO Training Reward Over Time', color='white', fontsize=14, fontweight='bold')
ax1.tick_params(colors='white')
ax1.spines['bottom'].set_color('#444')
ax1.spines['left'].set_color('#444')
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)
ax1.legend(facecolor='#2a2d3a', labelcolor='white', fontsize=9, loc='lower right')
ax1.grid(axis='y', color='#333', linewidth=0.5, alpha=0.7)

# ── Plot 2: Single Intersection Comparison ─────────────────────
ax2 = fig.add_subplot(2, 3, 4)
ax2.set_facecolor('#1a1d27')
ax2.bar(['Fixed-Time', 'RL Agent'], [328.79, 25.58],
        color=['#ef5350','#66bb6a'], width=0.5, edgecolor='none')
ax2.text(0, 333, '328.8s', ha='center', color='#ef5350', fontweight='bold', fontsize=11)
ax2.text(1, 30,  '25.6s',  ha='center', color='#66bb6a', fontweight='bold', fontsize=11)
ax2.annotate('', xy=(1, 40), xytext=(1, 310),
             arrowprops=dict(arrowstyle='->', color='#ffd54f', lw=2))
ax2.text(1.35, 170, '92.2%\nimproved', color='#ffd54f', fontsize=10, fontweight='bold', va='center')
ax2.set_ylabel('Avg Waiting Time (s)', color='white', fontsize=11)
ax2.set_title('Single Intersection', color='white', fontsize=13, fontweight='bold')
ax2.tick_params(colors='white')
ax2.spines['bottom'].set_color('#444')
ax2.spines['left'].set_color('#444')
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)
ax2.grid(axis='y', color='#333', linewidth=0.5, alpha=0.7)
ax2.set_ylim(0, 380)

# ── Plot 3: Grid Comparison ────────────────────────────────────
ax3 = fig.add_subplot(2, 3, 5)
ax3.set_facecolor('#1a1d27')
ax3.bar(['Fixed-Time', 'RL Agent'], [209.00, 40.57],
        color=['#ef5350','#66bb6a'], width=0.5, edgecolor='none')
ax3.text(0, 214, '209.0s', ha='center', color='#ef5350', fontweight='bold', fontsize=11)
ax3.text(1, 45,  '40.6s',  ha='center', color='#66bb6a', fontweight='bold', fontsize=11)
ax3.annotate('', xy=(1, 55), xytext=(1, 195),
             arrowprops=dict(arrowstyle='->', color='#ffd54f', lw=2))
ax3.text(1.35, 120, '80.6%\nimproved', color='#ffd54f', fontsize=10, fontweight='bold', va='center')
ax3.set_ylabel('Avg Waiting Time (s)', color='white', fontsize=11)
ax3.set_title('2x2 Grid Network', color='white', fontsize=13, fontweight='bold')
ax3.tick_params(colors='white')
ax3.spines['bottom'].set_color('#444')
ax3.spines['left'].set_color('#444')
ax3.spines['top'].set_visible(False)
ax3.spines['right'].set_visible(False)
ax3.grid(axis='y', color='#333', linewidth=0.5, alpha=0.7)
ax3.set_ylim(0, 260)

# ── Plot 4: Summary Table ──────────────────────────────────────
ax4 = fig.add_subplot(2, 3, 6)
ax4.set_facecolor('#1a1d27')
ax4.axis('off')
ax4.set_title('Project Summary', color='white', fontsize=13, fontweight='bold', pad=15)

stats = [
    ("Training Timesteps",   "200,000",  "white"),
    ("Training Duration",    "3h 18min", "white"),
    ("── Single Intersection ──", "",    "#4fc3f7"),
    ("  Fixed-Timer Wait",   "328.79s",  "#ef5350"),
    ("  RL Agent Wait",      "25.58s",   "#66bb6a"),
    ("  Improvement",        "92.2%",    "#ffd54f"),
    ("── 2x2 Grid ──",       "",         "#4fc3f7"),
    ("  Fixed-Timer Wait",   "209.00s",  "#ef5350"),
    ("  RL Agent Wait",      "40.57s",   "#66bb6a"),
    ("  Improvement",        "80.6%",    "#ffd54f"),
]

for i, (label, value, color) in enumerate(stats):
    y = 0.93 - i * 0.095
    ax4.text(0.02, y, label, transform=ax4.transAxes,
             color=color, fontsize=9, va='center',
             fontweight='bold' if '──' in label else 'normal')
    ax4.text(0.72, y, value, transform=ax4.transAxes,
             color=color, fontsize=9, fontweight='bold', va='center')

fig.suptitle('SUMO Traffic Signal Control — RL Agent Results',
             color='white', fontsize=16, fontweight='bold', y=1.01)

plt.tight_layout()
plt.savefig('results_graph.png', dpi=150, bbox_inches='tight',
            facecolor='#0f1117', edgecolor='none')
print("Graph saved -> results_graph.png")
plt.show()