"""OpenSees' stored tetrahedron stiffness and mass against the definition, K = int B^T D B dV and M = int rho N N dV:
shape functions from inverting a monomial basis at the nodes, collapsed Gauss-Legendre quadrature (8 points a side)."""
import glob, os, sys
import numpy as np
D0 = sys.argv[1]
REF4 = np.array([[1,0,0],[0,1,0],[0,0,1],[0,0,0]], float)
def nodes(name):
    r = np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]], float)            # any affine corner numbering
    if name.startswith("Four"): return r
    e = [(0,1),(1,2),(2,0),(0,3),(2,3),(1,3)]
    if name.endswith("Std"): e[4], e[5] = e[5], e[4]
    return np.vstack([r, [(r[a]+r[b])/2 for a,b in e]])
def basis(p, n):
    x,y,z = p; o=np.ones_like(x); q=0*x
    f=[o,x,y,z]; g=[[q,q,q],[o,q,q],[q,o,q],[q,q,o]]
    if n==10:
        f+=[x*x,y*y,z*z,x*y,y*z,z*x]; g+=[[2*x,q,q],[q,2*y,q],[q,q,2*z],[y,x,q],[q,z,y],[z,q,x]]
    return np.array(f), np.array(g)
def rule(m):
    t,w=np.polynomial.legendre.leggauss(m); t=(t+1)/2; w=w/2
    P=[];W=[]
    for a,wa in zip(t,w):
        for b,wb in zip(t,w):
            for c,wc in zip(t,w):
                P.append((a, b*(1-a), c*(1-a)*(1-b))); W.append(wa*wb*wc*(1-a)**2*(1-b))
    return np.array(P).T, np.array(W)
def four():
    s=5**.5; a=(5+3*s)/20; b=(5-s)/20
    P=np.full((4,3),b); P[0,0]=P[1,1]=P[2,2]=a
    return P.T, np.full(4,1/24)
def KM(name,X,E,nu,rho,q):
    r=nodes(name); n=len(r); V,_=basis(r.T,n); C=np.linalg.inv(V)      # N = C @ basis
    P,W=q; f,g=basis(P,n); N=C@f; dN=np.einsum('ij,jdk->idk',C,g)
    lam=E*nu/((1+nu)*(1-2*nu)); mu=E/(2*(1+nu))
    D=np.zeros((6,6)); D[:3,:3]=lam; D[range(3),range(3)]+=2*mu; D[range(3,6),range(3,6)]=mu
    K=np.zeros((3*n,3*n)); M=K.copy(); vol=0
    for k in range(len(W)):
        J=X.T@dN[:,:,k]; dJ=np.linalg.det(J); G=dN[:,:,k]@np.linalg.inv(J); dv=W[k]*dJ; vol+=dv
        B=np.zeros((6,3*n))
        for i in range(n):
            x,y,z=G[i]; B[:,3*i:3*i+3]=[[x,0,0],[0,y,0],[0,0,z],[y,x,0],[0,z,y],[z,0,x]]
        K+=B.T@D@B*dv; M+=rho*np.kron(np.outer(N[:,k],N[:,k]),np.eye(3))*dv
    return K,M,vol
def read(fn):
    h={}; rows=[]
    for l in open(fn):
        if l[0]=='#':
            w=l[1:].split(None,1); h[w[0]]=w[1].split() if len(w)>1 else []
        elif l.strip(): rows.append(l.split())
    return h,rows
print(f"{'element':22}{'shape':8}{'material':22}{'K exact':>10}{'K 4 pts':>10}{'M exact':>10}{'total mass':>12}")
for fn in sorted(glob.glob(D0+"/*Tetra*_state.txt")):
    h,rows=read(fn); name=h['element'][0]; X=np.array(h['coords'],float).reshape(-1,3); nd=X.size
    E,nu,rho=[float(h['params'][i]) for i in (1,3,5)]
    col=h['columns']; i0=[i for i,c in enumerate(col) if c.lower().startswith('k')][0]
    Kos=np.array(rows[0][i0:i0+nd*nd],float).reshape(nd,nd)
    hm,rm=read(fn.replace('_state','_mass')); Mos=np.array(rm[0][-nd*nd:],float).reshape(nd,nd)
    K,M,V=KM(name,X,E,nu,rho,rule(8)); K4=KM(name,X,E,nu,rho,four())[0] if nd==30 else K
    e=lambda a,b: abs(a-b).max()/abs(b).max()
    print(f"{name:22}{h['geometry'][0]:8}{h['material'][0]:22}{e(Kos,K):10.1e}{e(Kos,K4):10.1e}{e(Mos,M):10.1e}{Mos[::3,::3].sum()/(rho*V)-1:12.1e}")
