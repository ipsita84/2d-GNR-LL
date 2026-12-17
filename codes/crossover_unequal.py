"""Total Hall conductivity of the GNR across rho = 2N for two LLL levels of unequal linewidths (e = m* = 1, eps_r = 1, Delta = 0.15, mu at the lower level).
Compared: equal widths, Gamma_2 = 2 Gamma_1 and Gamma_2 = 5 Gamma_1, each constant or proportional to sqrt(B); the other levels have a constant width.
Also: T(2N) - 2 versus the linewidth for equal constant widths (linear in Gamma).  Output in units of e^2/(4 pi) versus rho.
Run:  python crossover_unequal.py > crossover_unequal.txt
"""
import numpy as np
import crossover_gnr as cross
from crossover_gnr import lev, sI
def rden(b,mu,G1,G2,Gs,pw):
    a,E=lev(b); w=np.full(len(E),Gs*b**pw); w[0:0]=0
    k=int(np.argmin(E)); 
    return E,k
def T2(rho,G1,G2,Gs,field_dep):
    """two lowest levels have widths G1,G2 (scaled as sqrt(b) if field_dep), others Gs; mu at lower level."""
    b=2/rho
    def widths(bb):
        a,E=lev(bb); k=np.sort(np.argsort(E)[:2]); w=np.full(len(E),Gs)
        f=np.sqrt(bb/b) if field_dep else 1.0
        w[k[0]]=G1*f; w[k[1]]=G2*f; return E,w
    E,w=widths(b); mu=E.min()
    # sigma^I with per-level widths (exact Lorentzians)
    a,E,rows=cross.Q(b); tot=0.0
    for n,s,m,t,v2 in rows:
        for al,ea,be,eb,sg in ((n,s*E[n],m,t*E[m],1),(m,t*E[m],n,s*E[n],-1)):
            M=1j*sg*v2
            Ga=w[al]; Gb=w[be]
            gb=1/(mu-eb+1j*Gb); ga=1/(mu-ea+1j*Ga)
            tot+=np.sum(np.real(M*gb*(np.conj(ga)-ga)))
    sI=tot*b/(2*np.pi)/(2*np.pi)
    def rho_el(bb):
        E,w=widths(bb)
        nu_p=.5+np.arctan((mu-E)/w)/np.pi; nu_m=.5+np.arctan((mu+E)/w)/np.pi
        return bb/(2*np.pi)*(nu_p.sum()-(1-nu_m).sum())
    h=1e-7*b; s2=(rho_el(b+h)-rho_el(b-h))/(2*h)
    return 4*np.pi*(sI+s2)
R=(30.0,30.002,30.0067,30.02,30.1)
print('rho =',R)
print("equal widths G=1e-4 : ",[round(float(T2(r,1e-4,1e-4,1e-4,False)),3) for r in R])
print("G2=2 G1 const       : ",[round(float(T2(r,1e-4,2e-4,1.5e-4,False)),3) for r in R])
print("G2=2 G1 ~sqrt(b)    : ",[round(float(T2(r,1e-4,2e-4,1.5e-4,True)),3) for r in R])
print("G2=5 G1 const       : ",[round(float(T2(r,1e-4,5e-4,2e-4,False)),3) for r in R])
print("G2=5 G1 ~sqrt(b)    : ",[round(float(T2(r,1e-4,5e-4,2e-4,True)),3) for r in R])
# deviation of the total at exactly 2N versus Gamma: linear?
print("T(2N)-2 vs Gamma (equal widths):",[ (G,round(float(T2(30.0,G,G,G,False))-2,4)) for G in (1e-3,3e-4,1e-4,3e-5)])
