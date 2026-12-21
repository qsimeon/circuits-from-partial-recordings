"""Local identifiability with unrestricted (full) noise covariance, zero-diagonal versus self-connection models.
Numerical Jacobian rank of the map from (W, Q) to the recorded lag-0 and lag-1 moments at three random stable circuits."""
import numpy as np
rng=np.random.default_rng(42)
def moments(W,Q):
    n=len(W); S0=np.linalg.solve(np.eye(n*n)-np.kron(W,W),Q.reshape(-1)).reshape(n,n); return S0, W@S0
def run(n,miss,zero_diag,trials=3):
    out=[]
    for t in range(trials):
        W=rng.uniform(0,1,(n,n)); 
        if zero_diag: np.fill_diagonal(W,0)
        W*=0.7/max(abs(np.linalg.eigvals(W)))
        A=rng.normal(size=(n,n)); Q=A@A.T+n*np.eye(n)
        wi=[(i,j) for i in range(n) for j in range(n) if (i!=j or not zero_diag)]
        qi=[(i,j) for i in range(n) for j in range(i,n)]
        def f(p):
            W2=np.zeros((n,n)); Q2=np.zeros((n,n))
            for k,(i,j) in enumerate(wi): W2[i,j]=p[k]
            for k,(i,j) in enumerate(qi): Q2[i,j]=Q2[j,i]=p[len(wi)+k]
            S0,S1=moments(W2,Q2)
            v=[S0[i,j] for i in range(n) for j in range(i,n) if (min(i,j),max(i,j)) not in miss]
            v+=[S1[i,j] for i in range(n) for j in range(n) if (min(i,j),max(i,j)) not in miss]
            return np.array(v)
        p0=np.array([W[i,j] for i,j in wi]+[Q[i,j] for i,j in qi]); h=1e-6
        J=np.array([(f(p0+h*e)-f(p0-h*e))/(2*h) for e in np.eye(len(p0))]).T
        s=np.linalg.svd(J,compute_uv=False); out.append((np.sum(s>s[0]*1e-8),len(p0)))
    return out
print("zero-diag, full Q, n=5 miss {0,1}:",run(5,{(0,1)},True))
print("self-conn, full Q, n=5 miss {0,1}:",run(5,{(0,1)},False))
print("zero-diag, full Q, n=4 miss {0,1}:",run(4,{(0,1)},True))
