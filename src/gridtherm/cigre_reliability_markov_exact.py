"""Independent exact Markov count moments for the transformer pair.
Stationary initialization; validates synthetic availability, not AC adequacy.
"""
from .cigre_reliability_refine import *
from .cigre_reliability_ensemble import intervals

def chains():
    p,m,_=transitions();s=np.array(list(product(range(2),repeat=3)));shared=np.array([[WEATHER[x[0],y[0]]*p[x[0],0,x[1],y[1]]*p[x[0],1,x[2],y[2]] for y in s] for x in s]);ss=np.array(list(product(range(2),repeat=2)));asset=[np.array([[WEATHER[x[0],y[0]]*p[x[0],j,x[1],y[1]] for y in ss] for x in ss]) for j in (0,1)];d=ss[:,1].astype(bool);pair=ss[:,0].astype(bool)&d
    return {'matched_constant':(np.kron(m[0],m[1]),pair),'independent_weather':(np.kron(*asset),np.kron(d,d).astype(bool)),'shared_unaligned':(shared,s[:,1].astype(bool)&s[:,2].astype(bool)),'shared_weather':(shared,s[:,1].astype(bool)&s[:,2].astype(bool))}

def count_moments(P,event,n=HOURS):
    pi=stationary(P);e=event.astype(float);p=pi@e;v=n*p*(1-p);z=e.copy()
    for h in range(1,n):
        z=P@z;v+=2*(n-h)*((pi*e)@z-p*p)
    off=~event;no_event=pi[off]@np.linalg.matrix_power(P[np.ix_(off,off)],n-1)@np.ones(off.sum());return p,n*p,v,1-no_event

def main():
    dest=Path('results/v069');df=pd.read_csv(dest/'weather_annual.csv');rows=[]
    for mode,(P,event) in chains().items():
        p,mean,var,prob=count_moments(P,event);x=df[df['mode']==mode].both_down.to_numpy();m,l,h=intervals(x);rows.append(dict(mode=mode,states=len(P),exact_hour_probability=p,exact_annual_mean=mean,exact_annual_sd=np.sqrt(var),exact_any_event_probability=prob,simulated_mean=m,simulated_ci_low=l,simulated_ci_high=h,simulated_fraction_any=(x>0).mean(),years=len(x)))
    pd.DataFrame(rows).to_csv(dest/'exact_availability.csv',index=False);print(pd.DataFrame(rows).to_string(index=False))
if __name__=='__main__':main()
