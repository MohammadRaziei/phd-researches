import numpy as np, time
def make_chain(N,L,dmin,eps):
    nb=int(L/eps)+3;iu=np.triu_indices(N,1)
    def bins(d):return (d/eps).astype(int),((d/eps+.5)).astype(int)
    def Eof(H1,H2):return ((H1*(H1-1)).sum()+(H2*(H2-1)).sum())//2
    def chain(gamma,burn,S,thin,seed,step=.5):
        rng=np.random.default_rng(seed)
        x=np.arange(N)*L/(N-1);D=np.abs(x[:,None]-x[None,:])[iu]
        b1,b2=bins(D);H1=np.bincount(b1,minlength=nb);H2=np.bincount(b2,minlength=nb);e=Eof(H1,H2)
        out=[];es=[];acc=0;tot=0
        for sw in range(burn+S*thin):
            for _ in range(N-2):
                i=rng.integers(1,N-1);xn=x[i]+step*(2*rng.random()-1);tot+=1
                if xn<=0 or xn>=L:continue
                o=np.delete(x,i)
                if np.min(np.abs(o-xn))<dmin:continue
                do=np.abs(o-x[i]);dn=np.abs(o-xn)
                a1,a2=bins(do);c1,c2=bins(dn)
                G1=H1-np.bincount(a1,minlength=nb)+np.bincount(c1,minlength=nb)
                G2=H2-np.bincount(a2,minlength=nb)+np.bincount(c2,minlength=nb)
                en=Eof(G1,G2)
                if gamma==0 or np.log(rng.random())<-gamma*(en-e):x[i]=xn;H1,H2,e=G1,G2,en;acc+=1
            if sw>=burn and (sw-burn)%thin==0:out.append(np.sort(x.copy()));es.append(e)
        return out,float(np.mean(es)),acc/tot
    return chain
def pattern_stats(X,N,L,u0s,ov=16):
    u=np.linspace(-1,1,ov*int(2*L)+1);res={}
    for u0 in u0s:
        d=u-u0;mask=abs(d)>2/L;K=2*np.pi*d
        P=np.array([abs(np.exp(1j*K[:,None]*x[None,:]).sum(1))**2/N for x in X])[:,mask]
        res[u0]=(P,d[mask])
    return res
def ess(s):
    s=np.asarray(s)-np.mean(s);n=len(s);ac=np.correlate(s,s,'full')[n-1:]/(s.var()*n);t=1
    for a in ac[1:]:
        if a<0.05:break
        t+=2*a
    return n/t
