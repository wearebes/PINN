"""Paper flower geometry; PINN Newton equation evaluated in float64 batches."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.optimize import minimize_scalar

THETA = np.arange(4096) * (2*np.pi/4096)
P = 4
TREE = None

def set_lobes(p):
    global P, TREE
    P = p
    r = 1 + .25*np.cos(P*THETA)
    TREE = cKDTree(np.column_stack((r*np.cos(THETA), r*np.sin(THETA))))

set_lobes(4)
OFFSETS = np.array([(-1,1),(0,1),(1,1),(-1,0),(0,0),(1,0),(-1,-1),(0,-1),(1,-1)])


def unique_nodes(nodes, inverse=False):
    # Fixed integer packing for the bounded N<=512 geometry avoids slow row sorting.
    assert np.max(np.abs(nodes)) < 4096
    codes=(nodes[:,0]+4096)*8192+nodes[:,1]+4096
    result=np.unique(codes,return_inverse=inverse)
    keys,indices=result if inverse else (result,None)
    xy=np.column_stack((keys//8192-4096,keys%8192-4096))
    return (xy,indices) if inverse else xy


def terms(t):
    c,s=np.cos(t),np.sin(t)
    r=1+.25*np.cos(P*t); rp=-.25*P*np.sin(P*t); rpp=-.25*P*P*np.cos(P*t)
    q=np.column_stack((r*c,r*s))
    dq=np.column_stack((rp*c-r*s,rp*s+r*c))
    ddq=np.column_stack((rpp*c-2*rp*s-r*c,rpp*s+2*rp*c-r*s))
    return q,dq,ddq


def implicit(xy):
    return np.hypot(xy[:,0],xy[:,1])-1-.25*np.cos(P*np.arctan2(xy[:,1],xy[:,0]))


def project(xy):
    # Same f/f' as PINN find_projection_theta, tol=1e-12, max_iter=80.
    coarse_dist, idx=TREE.query(xy)
    t=np.arctan2(xy[:,1],xy[:,0]) % (2*np.pi)
    active=np.ones(len(t),dtype=bool)
    for _ in range(80):
        ids=np.flatnonzero(active)
        if not len(ids): break
        q,dq,ddq=terms(t[ids]); v=q-xy[ids]
        f=np.sum(v*dq,axis=1); fp=np.sum(dq*dq+v*ddq,axis=1)
        step=np.divide(f,fp,out=np.zeros_like(f),where=abs(fp)>1e-18)
        t[ids]=(t[ids]-step)%(2*np.pi)
        active[ids]=(abs(f)>1e-12)&(abs(step)>1e-12)&(abs(fp)>1e-18)
    q,dq,ddq=terms(t); v=q-xy
    d=np.linalg.norm(v,axis=1)
    f=np.sum(v*dq,axis=1); fp=np.sum(dq*dq+v*ddq,axis=1)
    bad=(abs(f)>1e-10)|(fp<=0)|(d>coarse_dist+1e-12)
    # Refine the globally sampled nearest candidate when radial Newton is wrong.
    for k in np.flatnonzero(bad):
        def ds(z):
            r=1+.25*np.cos(P*z)
            return (r*np.cos(z)-xy[k,0])**2+(r*np.sin(z)-xy[k,1])**2
        t0=THETA[idx[k]]; dt=2*np.pi/4096
        opt=minimize_scalar(ds,bounds=(t0-2*dt,t0+2*dt),method='bounded',options={'xatol':1e-14})
        z=opt.x
        for _ in range(12):
            q1,d1,d2=terms(np.array([z])); v1=q1-xy[k]
            f1=float(np.sum(v1*d1)); fp1=float(np.sum(d1*d1+v1*d2))
            if abs(f1)<1e-14: break
            if fp1<=0: raise RuntimeError('Nonminimum fallback')
            z-=f1/fp1
        t[k]=z%(2*np.pi)
    q,dq,ddq=terms(t); v=q-xy
    d=np.linalg.norm(v,axis=1); residual=abs(np.sum(v*dq,axis=1))
    if np.any(residual>1e-10) or np.any(d>coarse_dist+1e-11):
        raise RuntimeError('Projection validation failed')
    sdf=np.where(implicit(xy)<0,-d,d)
    r=1+.25*np.cos(P*t); rp=-.25*P*np.sin(P*t); rpp=-.25*P*P*np.cos(P*t)
    kappa=(r*r+2*rp*rp-r*rpp)/(r*r+rp*rp)**1.5
    return sdf,kappa,int(bad.sum()),float(residual.max())


def geometry(n, uvw):
    h=1/n; shift=h*(uvw[:2]-.5); psi=np.pi/2*uvw[2]
    c,s=np.cos(psi),np.sin(psi); rotation=np.array([[c,s],[-s,c]])
    # Curve sampling with arc steps <=0.2h, then candidate grid cells + neighbours.
    nt=int(np.ceil(2*np.pi*max(1.601, np.hypot(1.25,.25*P))*n/.2))
    t=np.arange(nt)*2*np.pi/nt; r=1+.25*np.cos(P*t)
    curve=np.column_stack((r*np.cos(t),r*np.sin(t)))@rotation+shift
    cells=np.floor(curve*n).astype(np.int64)
    around=np.array([(i,j) for i in [-1,0,1] for j in [-1,0,1]])
    candidates=unique_nodes((cells[:,None,:]+around).reshape(-1,2))
    # Exactly the PINN axial sign-change sampling rule, evaluated in a narrow band.
    axis=np.array([(0,0),(1,0),(-1,0),(0,1),(0,-1)])
    xyz=((candidates[:,None,:]+axis+.5)/n-shift)@rotation.T
    f=implicit(xyz.reshape(-1,2)).reshape(-1,5)
    nodes=candidates[np.any(f[:,:1]*f[:,1:]<=0,axis=1)]
    patch_offsets=np.array([(i,j) for i in range(-2,3) for j in range(-2,3)])
    stencil=nodes[:,None,:]+patch_offsets
    unique,inverse=unique_nodes(stencil.reshape(-1,2),inverse=True)
    xy=((unique+.5)/n-shift)@rotation.T
    sdf,kappa,bad,res=project(xy)
    patch=(sdf[inverse]*n).reshape(-1,5,5)
    target=(kappa[inverse].reshape(-1,25)[:,12]/n).astype(np.float32).astype(np.float64)
    phi9=np.column_stack([patch[:,2+i,2+j] for i,j in OFFSETS]).astype(np.float32)
    nx=[];ny=[]
    for i,j in OFFSETS:
        dx=patch[:,3+i,2+j]-patch[:,1+i,2+j]
        dy=patch[:,2+i,3+j]-patch[:,2+i,1+j]
        mag=np.hypot(dx,dy)
        if np.any(mag==0): raise RuntimeError('Zero normal')
        nx.append(dx/mag);ny.append(dy/mag)
    features=np.column_stack([phi9,*nx,*ny]).astype(np.float32)
    return phi9,features,target,{'projected':len(xy),'fallback':bad,'residual':res},nodes


def _circle_interface_nodes(q: float, offset: np.ndarray) -> np.ndarray:
    cx, cy = (float(offset[0]), float(offset[1]))
    nodes: set[tuple[int, int]] = set()
    for j in range(int(np.ceil(cy - q)), int(np.floor(cy + q)) + 1):
        remaining = q * q - (j - cy) ** 2
        if remaining < 0.0:
            continue
        root = np.sqrt(max(remaining, 0.0))
        for x_crossing in (cx - root, cx + root):
            lo = int(np.floor(x_crossing))
            nodes.add((lo, j))
            nodes.add((lo + 1, j))
    for i in range(int(np.ceil(cx - q)), int(np.floor(cx + q)) + 1):
        remaining = q * q - (i - cx) ** 2
        if remaining < 0.0:
            continue
        root = np.sqrt(max(remaining, 0.0))
        for y_crossing in (cy - root, cy + root):
            lo = int(np.floor(y_crossing))
            nodes.add((i, lo))
            nodes.add((i, lo + 1))
    return np.asarray(sorted(nodes), dtype=np.int64)

def _circle_features(q: float, offset: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    nodes = _circle_interface_nodes(q, offset)
    local = np.empty((len(nodes), 5, 5), dtype=np.float64)
    for a, dr in enumerate(range(-2, 3)):
        for b, dc in enumerate(range(-2, 3)):
            local[:, a, b] = np.sqrt(
                (nodes[:, 0] + dr - float(offset[0])) ** 2
                + (nodes[:, 1] + dc - float(offset[1])) ** 2
            ) - float(q)
    offsets = np.asarray(
        [(-1, 1), (0, 1), (1, 1), (-1, 0), (0, 0), (1, 0), (-1, -1), (0, -1), (1, -1)],
        dtype=np.int64,
    )
    phi9 = np.column_stack([local[:, 2 + dr, 2 + dc] for dr, dc in offsets]).astype(np.float32)
    nx = np.empty_like(phi9)
    ny = np.empty_like(phi9)
    for k, (dr, dc) in enumerate(offsets):
        dx = local[:, 2 + dr + 1, 2 + dc] - local[:, 2 + dr - 1, 2 + dc]
        dy = local[:, 2 + dr, 2 + dc + 1] - local[:, 2 + dr, 2 + dc - 1]
        magnitude = np.sqrt(dx * dx + dy * dy)
        nx[:, k] = dx / magnitude
        ny[:, k] = dy / magnitude
    features = np.concatenate([phi9, nx, ny], axis=1).astype(np.float32)
    return phi9, features
