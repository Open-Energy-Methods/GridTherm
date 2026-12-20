"""One independent full-year replay with changed battery ratings, plus saved AC samples."""
from .cigre_capacity_qualification import *
from .cigre_reliability_audit import audit_sample
from .cigre_study import thermal_step
from .network_dispatch import steady_rises

def main():
    dest=Path('results/v070d');a,d,r,codes,_,_=trajectory(0,'shared_weather');m=matrices(codes);oo,gg=steady_rises(.55);sample=[];full={}
    for name,p,e in CONFIGS[1:]:
        out,s,u=simulate_capacity(a,d,r,*m,True,True,np.array([4,9]),0,0.,0,0.,True,True,p,e,1.2*p)
        assert not out[:,9].any() and np.max(np.abs(u.sum(1)-out[:,0]))<1e-8
        ids=np.unique(np.r_[np.arange(WARM,len(a),197),np.argsort(out[WARM:,0])[-8:]+WARM,np.argsort(out[WARM:,2])[-8:]+WARM])
        sample.extend(sample_row(0,'shared_weather',name,int(h-WARM),codes[h],a[h],out[h],s[h]) for h in ids)
        if name=='nominal':
            old,old_s=simulate69(a,d,r,*m,True,True,np.array([4,9]),0,0.,0,0.,True,True);assert np.array_equal(old,out) and np.array_equal(old_s,s)
        if name=='double_power':
            state=np.tile([a[0]+1.08*oo,1.10*gg],(2,1));mx=np.zeros(6);soc=0.
            for h in range(len(a)):
                top=topology(int(codes[h]));c=circuit(top);v=solve(s[h],top);oil=[];hot=[];lim=c.limit.copy();lim[:4]=np.repeat(out[h,13:15],2)
                for j,av in enumerate(top.transformers):state[j],x,y=thermal_step(state[j],max(v['current'][2*j:2*j+2]),a[h],av);oil.append(x);hot.append(y)
                assert v['ok'] and np.all(v['current']<=lim+1e-7) and np.all(v['vm'][c.ids]>=VMIN-1e-7) and np.all(v['vm'][c.ids]<=VMAX+1e-7)
                assert max(oil)<=OIL_MAX+1e-7 and max(hot)<=HOT_MAX+1e-7 and out[h,17]<=1.2*p+1e-9
                soc+=ETA*out[h,6]-out[h,7]/ETA;assert -1e-7<=soc<=2*e+1e-7 and not(out[h,6]>1e-8 and out[h,7]>1e-8)
                err=[abs(max(oil)-out[h,1]),abs(max(hot)-out[h,2]),abs(soc-out[h,8]),abs(s[h].real.sum()-(d[h].real.sum()-out[h,0]-out[h,5]+out[h,6]-out[h,7])),v['balance'],abs(max(v['current'][:4])-out[h,11])];mx=np.maximum(mx,err)
            assert max(mx)<1e-6
            full=dict(hours=len(a),maximum_errors=mx.tolist(),peak_hot=float(out[:,2].max()),peak_oil=float(out[:,1].max()))
    pd.DataFrame(sample).to_csv(dest/'sample.csv',index=False);df=audit_sample(dest/'sample.csv');df.to_csv(dest/'sample_audit.csv',index=False);assert not df.failed.any()
    meta=dict(default_hourly_exact=True,sample_cases=len(df),sample_failed=int(df.failed.sum()),sample_maxima={k:float(df[k].max()) for k in ['voltage_error','current_error','saved_vm_error','balance']},full_double_power_replay=full,external=False);(dest/'audit.json').write_text(json.dumps(meta,indent=2)+'\n');print(meta)
if __name__=='__main__':main()
