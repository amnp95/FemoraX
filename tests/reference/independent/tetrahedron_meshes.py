"""OpenSees itself on whole meshes with known answers: every boundary node is given the exact field, the inside is solved.
linear: constant strain. bending: pure bending, u quadratic (exact for a correct 10-node element with straight edges)."""
import itertools, subprocess, sys, os
import numpy as np
OS=os.path.abspath(sys.argv[1]); W=sys.argv[2]; E,nu=1000.,.3
def mesh(n,ten,distort,curved,rng):
    m=n+1; X=np.array([[i,j,k] for i in range(m) for j in range(m) for k in range(m)],float)/n
    inside=((X>1e-9)&(X<1-1e-9)).all(1); X[inside]+=distort/n*rng.uniform(-1,1,(inside.sum(),3))
    id=lambda i,j,k:(i*m+j)*m+k; T=[]
    for c in itertools.product(range(n),repeat=3):
        for p in itertools.permutations(range(3)):
            q=list(c); v=[id(*q)]
            for a in p: q[a]+=1; v.append(id(*q))
            if np.linalg.det(X[v[1:]]-X[v[0]])<0: v[1],v[2]=v[2],v[1]
            T.append(v)
    if ten:
        X=list(X); mid={}
        for v in T:
            for a,b in ((0,1),(1,2),(2,0),(0,3),(2,3),(1,3)):
                key=(min(v[a],v[b]),max(v[a],v[b]))
                if key not in mid:
                    x=(X[v[a]]+X[v[b]])/2
                    if ((x>1e-9)&(x<1-1e-9)).all(): x=x+curved/n*rng.uniform(-1,1,3)
                    mid[key]=len(X); X.append(x)
                v.append(mid[key])
        X=np.array(X)
    return X,T
def field(kind,X):
    x,y,z=(X-[0,.5,.5]).T
    if kind=='linear':
        A=1e-3*np.array([[1,2,-1],[.5,-1,3],[2,1,.7]]); return X@A.T
    c=1.; return np.c_[c/E*x*z,-nu*c/E*y*z,-c/(2*E)*(x*x+nu*(z*z-y*y))]
def run(tag,n,ten,kind,distort,curved):
    X,T=mesh(n,ten,distort,curved,np.random.default_rng(1)); U=field(kind,X)
    b=((X<1e-9)|(X>1-1e-9)).any(1); f=f"{W}/{tag}.tcl"; o=f"{W}/{tag}.out"
    with open(f,'w') as g:
        g.write("wipe\nmodel BasicBuilder -ndm 3 -ndf 3\n")
        for i,x in enumerate(X): g.write("node %d %.17g %.17g %.17g\n"%(i+1,*x))
        g.write(f"nDMaterial ElasticIsotropic 1 {E} {nu} 0.0\n")
        el='TenNodeTetrahedron' if ten else 'FourNodeTetrahedron'
        for i,v in enumerate(T): g.write(f"element {el} {i+1} {' '.join(str(a+1) for a in v)} 1 0 0 0\n")
        g.write("timeSeries Linear 1\npattern Plain 1 1 {\n")
        for i in np.flatnonzero(b):
            for d in range(3): g.write("sp %d %d %.17g\n"%(i+1,d+1,U[i,d]))
        g.write("}\nconstraints Transformation\nnumberer RCM\nsystem UmfPack\ntest NormDispIncr 1e-14 20 0\nalgorithm Newton\nintegrator LoadControl 1.0\nanalysis Static\nputs \"rc [analyze 1]\"\n")
        g.write(f"set fo [open {o} w]\nfor {{set i 1}} {{$i<={len(X)}}} {{incr i}} {{ puts $fo [format \"%.17g %.17g %.17g\" [nodeDisp $i 1] [nodeDisp $i 2] [nodeDisp $i 3]] }}\nclose $fo\n")
    r=subprocess.run([OS,f],capture_output=True,text=True)
    if 'rc 0' not in r.stdout+r.stderr: return float('nan'),b
    u=np.loadtxt(o); return abs(u-U)[~b].max()/abs(U).max(), len(X)
cases=[('t4 linear, distorted',3,0,'linear',.2,0),('t10 linear, distorted',2,1,'linear',.2,0),('t10 linear, curved edges',2,1,'linear',.2,.05),
 ('t10 bending, distorted',2,1,'bending',.2,0),('t10 bending, curved, 2 a side',2,1,'bending',.2,.05),('t10 bending, curved, 4 a side',4,1,'bending',.2,.05)]+[(f't4 bending, {n} cells a side',n,0,'bending',.2,0) for n in (2,4,8,16)]
for i,(name,*a) in enumerate(cases): print(f"{name:32} largest error inside / largest displacement {run('c%d'%i,*a)[0]:.2e}",flush=True)
