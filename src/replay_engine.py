"""Frozen snap engine with passive trace hooks. No RNG or state changes."""
import numpy as np
import zlib
N=10000
def simulate_trace(r,opener,pool,a,clubs,kind,adjust,n=N,observer=None):
    rng=np.random.default_rng(zlib.crc32((r.game_id+"|game|"+kind).encode()))
    ix=rng.integers(len(opener),size=n);start=opener[ix]
    score=np.zeros((n,2),int);halftime=np.zeros_like(score)
    stats=np.zeros((n,2,5),int)
    bad=np.zeros(n,bool);draws=rejects=0
    for half in (1,2):
        v=start[:,:,half-1]
        # side 0=home, 1=away. Initial scoring and elapsed kickoff interval
        # are paired observed historical values, not simulated target data.
        side=1-v[:,0].astype(int);d,t,f,c,ot,dt=[v[:,j].astype(int).copy() for j in range(1,7)]
        score+=v[:,7:9].astype(int)
        if observer is not None:observer.trace_open(half,side,d,t,f,c,score,v)
        alive=~bad
        stats[np.arange(n)[alive],side[alive],0]+=1
        for step in range(400):
            j=np.flatnonzero(alive)
            if not len(j):break
            for attempt in range(48):
                if not len(j):break
                off=np.where(side[j]==0,clubs[r.home_team],clubs[r.away_team])
                de=np.where(side[j]==0,clubs[r.away_team],clubs[r.home_team])
                m=score[j,side[j]]-score[j,1-side[j]]
                k,l=pool.draw(d[j],t[j],f[j],m,c[j],np.full(len(j),half),ot[j],dt[j],off,de,rng,adjust)
                vals=a[k]
                if kind=="snap":
                    action,y,own,opp,gap,term,he,sw,fd,nd,line,clean,od,dd,huddle,bd,bt,bf,bod,bdd=vals.T
                    term=term.astype(bool);clean=clean.astype(bool)
                    nf=np.where(clean,f[j]-y,f[j]+fd)
                    first=np.where(clean,y>=t[j],nd==1)
                    newd=np.where(clean,np.where(first,1,d[j]+1),nd)
                    newt=np.where(first,np.minimum(10,nf),np.where(clean,t[j]-y,t[j]+fd+line))
                    newd=np.where(term,bd,newd);newt=np.where(term,bt,newt);nf=np.where(term,bf,nf)
                    no=ot[j]+np.where(term,bod,od);nt=dt[j]+np.where(term,bdd,dd)
                    counts=np.column_stack([action<2,action==0,action==1,huddle])
                else:
                    own,opp,gap,sn,dr,ru,hu,he,sw,bd,bt,bf,bod,bdd=vals.T
                    term=np.ones(len(j),bool);newd=bd;newt=bt;nf=bf
                    no=ot[j]+bod;nt=dt[j]+bdd
                    counts=np.column_stack([sn,dr,ru,hu])
                he=he.astype(bool);sw=sw.astype(bool)
                valid=(l>=0)&(gap<=c[j])&(he|(gap<c[j]))
                valid &= he|((newd>=1)&(newd<=4)&(nf>=1)&(nf<=99)&(newt>=1)&(newt<=nf)&(no>=0)&(no<=3)&(nt>=0)&(nt<=3))
                # Optional research geometry gate; no change to default
                # engine behavior, RNG or observer on existing runs.
                if observer is not None and hasattr(observer,"feasible"):
                    valid &= observer.feasible(j,side[j],k,f[j],own,opp,valid.copy())
                draws+=len(j);rejects+=int((~valid).sum())
                if valid.any():
                    q=j[valid];old=side[q].copy()
                    if observer is not None:
                        observer.accept(q,old,k[valid],f[q].copy(),own[valid],opp[valid])
                    if observer is not None:observer.trace_step(q,old,k[valid],half,c[q],d[q],t[q],f[q],score[q],own[valid],opp[valid],gap[valid],he[valid],sw[valid],newd[valid],newt[valid],nf[valid],term[valid])
                    score[q,old]+=own[valid].astype(int);score[q,1-old]+=opp[valid].astype(int)
                    stats[q,old,1:]+=counts[valid].astype(int)
                    c[q]-=np.where(he[valid],c[q],gap[valid]).astype(int)
                    end=he[valid]
                    alive[q[end]]=False
                    keep=~end;z=q[keep];flip=sw[valid][keep]
                    side[z]=np.where(flip,1-side[z],side[z])
                    d[z]=newd[valid][keep].astype(int);t[z]=newt[valid][keep].astype(int);f[z]=nf[valid][keep].astype(int)
                    ot[z]=np.where(flip,nt[valid][keep],no[valid][keep]).astype(int)
                    dt[z]=np.where(flip,no[valid][keep],nt[valid][keep]).astype(int)
                    new=term[valid][keep];stats[z[new],side[z[new]],0]+=1
                j=j[~valid]
            if len(j):bad[j]=True;alive[j]=False
        bad|=alive
        if (c[~bad]!=0).any():raise ValueError("Completed half with residual clock")
        if half==1:halftime=score.copy()
    if (score<0).any() or (halftime>score).any():raise ValueError("Invalid scores")
    np.testing.assert_array_equal(stats[:,:,1],stats[:,:,2]+stats[:,:,3])
    keep=~bad
    if observer is not None:observer.finish(keep)
    return score[keep],halftime[keep],stats[keep],dict(paths=int(keep.sum()),invalid=float(bad.mean()),rejection=rejects/max(draws,1))
