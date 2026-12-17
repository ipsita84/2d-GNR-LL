"""Total Hall conductivity of the Dirac cone with all levels of equal constant linewidth Gamma (e = v_F = 1, eB = 1).
sigma^I: Kubo-Bastin Fermi-surface term from the exact LL eigenstates of H = v_F (pi_x sigma_x + pi_y sigma_y);
sigma^II: Streda formula, d(rho_el)/dB at fixed mu, broadened density measured from neutrality (zero mode half filled).
Output in units of e^2/(4 pi).  The total vanishes at mu = 0 and tends to +1 (i.e. e^2/(4 pi)) for mu >> Gamma.
Run:  python total_dirac.py > total_dirac.txt
"""
import numpy as np
NO=160
def build(b):
    a=np.diag(np.sqrt(np.arange(1,NO)),1)             # a|n>=sqrt(n)|n-1>
    sx=np.array([[0,1],[1,0]],complex); sy=np.array([[0,-1j],[1j,0]]); I=np.eye(NO)
    ell=1/np.sqrt(b)
    px=(a+a.T)/(np.sqrt(2)*ell); py=1j*(a-a.T)/(np.sqrt(2)*ell)
    H=np.kron(px,sx)+np.kron(py,sy)                    # v_F = 1
    keep=np.ones(2*NO,bool); keep[2*(NO-1)]=False       # removes the spurious zero mode |NO-1,up> of the truncation
    f=lambda M: M[np.ix_(keep,keep)]
    return f(H),f(np.kron(I,sx)),f(np.kron(I,sy))
def eig(b):
    H,vx,vy=build(b); E,U=np.linalg.eigh(H); k=np.abs(E)<0.8*np.sqrt(2*b)*np.sqrt(NO)  # drop truncation edge
    return E[k],U[:,k],vx,vy
def sigI(b,mu,G):
    E,U,vx,vy=eig(b)
    Vx=U.conj().T@vx@U; Vy=U.conj().T@vy@U
    gr=1/(mu-E+1j*G); ga=np.conj(gr)
    tr=np.einsum('ab,b,ba,a->',Vy,gr,Vx,ga-gr)
    return b/(2*np.pi)/(2*np.pi)*tr.real
def rho(b,mu,G):
    E=eig(b)[0]
    nu=.5+np.arctan((mu-E)/G)/np.pi                     # relative to neutrality: filled fraction minus fraction filled at neutrality
    nu0=(E<-1e-9).astype(float)+0.5*(np.abs(E)<=1e-9)
    return b/(2*np.pi)*(nu-nu0).sum()
def sigII(b,mu,G):
    h=1e-6*b; return (rho(b+h,mu,G)-rho(b-h,mu,G))/(2*h)
b=1.0
print("omega_B =",np.sqrt(2*b))
for G in (0.02,0.005):
    print("Gamma",G)
    for mu in (0,0.1*G,0.5*G,G,2*G,5*G,20*G,0.5):
        sI,sII=sigI(b,mu,G),sigII(b,mu,G)
        print("  mu/Gamma %7.2f  4pi sI %9.5f  4pi sII %9.5f  total %9.5f"%(mu/G,4*np.pi*sI,4*np.pi*sII,4*np.pi*(sI+sII)))
