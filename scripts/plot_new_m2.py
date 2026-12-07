"""Plot saved measurements only; no policy execution."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path('artifacts/new_m2')
s=json.loads((root/'summary.json').read_text())
c=s['configurations']; m=c['micro']; labels=['FP32','FP16']; colors=['#28548c','#d56a2d']
fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
axes[0].bar(labels,[72,72],color=colors)
axes[0].set(ylabel='Closed-loop success (%)',ylim=(0,100),title='Same 50 seeds')
for i in range(2): axes[0].text(i,75,'36/50',ha='center')
for ax,key,title in [(axes[1],'chunk_end_to_end_ms','Warm chunk decision p95'),(axes[2],'allocated_peak_mib','Peak torch allocated')]:
    vals=[m[p][key]['p95'] if isinstance(m[p][key],dict) else m[p][key] for p in ['fp32','fp16']]
    ax.bar(labels,vals,color=colors)
    ax.set(title=title,ylabel='ms' if ax is axes[1] else 'MiB',ylim=(0,max(vals)*1.2))
    for i,v in enumerate(vals): ax.text(i,v*1.02,f'{v:.2f}',ha='center')
fig.suptitle('Official ACT / AlohaTransferCube | RTX 4060 8GB | No training')
fig.savefig(root/'tradeoff.png',dpi=160)
plt.close(fig)
