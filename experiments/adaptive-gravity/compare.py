import numpy as np, re, csv
from pathlib import Path
import matplotlib.pyplot as plt
fig,ax=plt.subplots(figsize=(8,4.6),layout='constrained')
names=['Reference','Stronger Newmark','Added stiffness damping','Estimated parameters']
with open('results.csv','w') as out:
 w=csv.writer(out)
 w.writerow('case passed steps retries GMRES seconds peak_N head28_mm head56_mm relative_stress_L2 max_component_delta_Pa'.split())
 for key,name in zip('ABCD',names):
    log=Path(key+'.log')
    if not log.exists():continue
    s=log.read_text()
    rows=[l.split() for l in s.splitlines() if l.startswith('time ')]
    if not rows:continue
    ax.semilogy([0]+[int(r[5]) for r in rows],[130090.989]+[float(r[13]) for r in rows],label=key+'  '+name)
    sec=re.search(r'seconds ([\d.]+) converged (\d)',s)
    if not sec:continue
    row=[key,sec[2],len(rows),s.count('rollback step'),sum(int(l.split()[-1]) for l in s.splitlines() if l.startswith('attempt ')),sec[1],rows[-1][13]]
    if sec[2]=='1':
        heads=re.findall(r'final head (\d+) settlement_mm (\S+)',s)
        assert [i for i,v in heads]==['28','56'],heads
        a=np.fromfile('A.bin')
        b=np.fromfile(key+'.bin')
        assert a.shape==b.shape and np.isfinite(b).all() and np.linalg.norm(a)>0 and len(a)%6==0
        row += [v for i,v in heads]+[np.linalg.norm(a-b)/np.linalg.norm(a),np.max(abs(a-b))]
    w.writerow(row)
ax.axhline(1.30091,color='gray',ls=':',label='Target 1.30 N')
ax.set(xlabel='Accepted plastic gravity step',ylabel='Peak static imbalance (N)',title='Two-pile bent • adaptive implicit gravity')
ax.grid(alpha=.18)
ax.legend(fontsize=9)
fig.savefig('comparison.svg')
