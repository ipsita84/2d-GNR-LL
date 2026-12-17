import numpy as np
D=0.15; er=1.0; NL=400
def spec(ec):
    a=ec*(np.arange(NL)+.5)-er; E=np.sqrt(a*a+D*D); return a,E
def KG(ec,mu,eta=1e-9):
    """Kubo-Greenwood, omega=0, T=0: sigma_yx per e^2 = i*deg*sum (f_n-f_m)/(Em-En) <m|vx|n><n|vy|m>/(i eta-(Em-En)); deg=ec/2pi, i.e. units e=m*=1."""
    a,E=spec(ec); tot=0j
    for n in range(NL-1):
        m=n+1
        for s in (1,-1):
            for t in (1,-1):
                Q=1-s*t*(D*D-a[n]*a[m])/(E[n]*E[m]); v2=ec*m*Q/4
                for (al,ea),(be,eb) in (((n,s*E[n]),(m,t*E[m])),((m,t*E[m]),(n,s*E[n]))):
                    # state al=n_idx: summand with (n->al, m->be): <be|vx|al><al|vy|be> = M_{al,be} = i sgn(be-al)|v|^2
                    M=1j*np.sign(be-al)*v2
                    fa=float(ea<mu); fb=float(eb<mu)
                    tot+=1j*(fa-fb)/(eb-ea)*M/(1j*eta-(eb-ea))
    return (tot*ec/(2*np.pi)).real
ec=0.07; a,E=spec(ec); Es=np.sort(E)
s0=KG(ec,0.0)
for k in (1,2,3,4):
    mu=(Es[k-1]+Es[k])/2
    print(k,"2pi*(sigma(mu)-sigma(neutral)) =",round(2*np.pi*(KG(ec,mu)-s0),5))
