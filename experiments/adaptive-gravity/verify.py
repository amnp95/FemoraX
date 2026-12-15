from pathlib import Path
import h5py,numpy as np
for stem in ('response','forces'):
    path,=Path('.').glob(stem+'*.vtkhdf')
    with h5py.File(path) as f:
        g=f['VTKHDF']
        t=g['Steps/Values'][:]
        assert t.size and np.isfinite(t).all() and np.all(np.diff(t)>0)
        print(path,t.size,t[0],t[-1])
        for group in ('PointData','CellData'):
            if group not in g:continue
            for name,d in g[group].items():
                if not isinstance(d,h5py.Dataset):continue
                peak=0.
                for i in range(0,len(d),100000):
                    v=d[i:i+100000]
                    assert np.isfinite(v).all()
                    peak=max(peak,float(np.max(abs(v))))
                print(group,name,d.shape,peak)
