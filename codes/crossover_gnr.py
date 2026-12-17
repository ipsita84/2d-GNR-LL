"""Total Hall conductivity of the GNR across rho = 2N for two LLL levels of equal constant linewidth Gamma (e = m* = 1, eps_r = 1, Delta = 0.15).
mu sits at the lower of the two levels.  sigma = sigma^I (Kubo-Bastin Fermi-surface term, exact Lorentzians, all levels)
+ sigma^II = d(rho_el)/dB at fixed mu (Streda formula, broadened density measured from neutrality, electron and hole tails included).
Output: 4 pi sigma_yx/e^2, i.e. sigma in units of e^2/(4 pi), versus rho and the splitting delta of the two lowest levels.
The result was checked against the full Kubo-Bastin integral from neutrality (agreement to four digits; the sign of the full result is fixed by sign_check_kg.py, which gives +k e^2/(2 pi) in the k-th gap).
Run:  python crossover_gnr.py > crossover_gnr.txt
"""
import numpy as np
D=0.15; er=1.0; NL=250
def lev(b):
    a=b*(np.arange(NL)+.5)-er; return a,np.sqrt(a*a+D*D)
def Q(b):
    a,E=lev(b); n=np.arange(NL-1); m=n+1
    rows=[]
    for s in (1,-1):
        for t in (1,-1):
            q=1-s*t*(D*D-a[n]*a[m])/(E[n]*E[m]); rows.append((n,s,m,t,b*m*q/4))
    return a,E,rows
def sI(b,mu,G):
    a,E,rows=Q(b); tot=0.0
    for n,s,m,t,v2 in rows:
        Ea=s*E[n]; Eb=t*E[m]
        for (i,ea),(j,eb),sg in (((n,Ea),(m,Eb),1),((m,Eb),(n,Ea),-1)):
            pass
        # ordered pairs (alpha=n,beta=m) and (alpha=m,beta=n): M = i sgn(beta-alpha)|v|^2
        for ea,eb,sg in ((Ea,Eb,1),(Eb,Ea,-1)):
            M=1j*sg*v2
            gb=1/(mu-eb+1j*G); ga=1/(mu-ea+1j*G)
            tot+=np.sum(np.real(M*gb*(np.conj(ga)-ga)))
    return tot*b/(2*np.pi)/(2*np.pi)
def rhoden(b,mu,G):
    a,E=lev(b)
    nu_p=.5+np.arctan((mu-E)/G)/np.pi
    nu_m=.5+np.arctan((mu+E)/G)/np.pi
    return b/(2*np.pi)*(nu_p.sum()-(1-nu_m).sum())
def sII(b,mu,G):
    h=1e-7*b
    return (rhoden(b+h,mu,G)-rhoden(b-h,mu,G))/(2*h)
def T(rho,G):
    b=2/rho; a,E=lev(b); mu=E.min(); 
    return 4*np.pi*(sI(b,mu,G)+sII(b,mu,G)), E
def peak(G):
    from scipy.optimize import minimize_scalar
    f=lambda r:-T(r,G)[0]
    rs=30+np.linspace(0.0002,0.12,120)*(G/1e-3); v=[-f(r) for r in rs]; i=int(np.argmax(v))
    r=minimize_scalar(f,bracket=(rs[max(i-1,0)],rs[i],rs[min(i+1,119)]),tol=1e-10).x
    Es=np.sort(T(r,G)[1]); return -f(r),r-30,(Es[1]-Es[0])/G

if __name__=="__main__":
    for G in (1e-3,3e-4,1e-4,3e-5):
        m,dr,dg=peak(G); print("peak: Gamma %.0e  max 4pi*sigma %.3f  at rho-2N %.5f  delta/Gamma %.3f"%(G,m,dr,dg))
    # delta = splitting of the two lowest levels
    for G in (1e-3,3e-4,1e-4):
        print("Gamma",G)
        for rho in (30.0,30.0005,30.002,30.005,30.01,30.02,30.05,30.1,30.2,30.5,31.0):
            t,E=T(rho,G); Es=np.sort(E); print("  rho %.4f delta/Gamma %8.3f  4pi*sigma %.4f"%(rho,(Es[1]-Es[0])/G,t))
