// Node replay of the actual connector-runtime calculation. Read pinned bytes
// using the Python downloader first. No additional npm dependencies.
import fs from 'node:fs'; import path from 'node:path'; import crypto from 'node:crypto';
const root=process.argv[2]||'external_benchmarks/rts_source';
const paths=["SourceData/bus.csv","SourceData/gen.csv","SourceData/branch.csv","timeseries_data_files/Load/DAY_AHEAD_regional_Load.csv","timeseries_data_files/Hydro/DAY_AHEAD_hydro.csv","timeseries_data_files/PV/DAY_AHEAD_pv.csv","timeseries_data_files/RTPV/DAY_AHEAD_rtpv.csv","timeseries_data_files/WIND/DAY_AHEAD_wind.csv"];
const hashes=['0295a8c5d6634874d9253b2222d9fb995e65bcba','f7811443081656378ff00a15578129d73e83f048','ab9e5a6b7f38ed74e0b8f035333b6a6776f05163','6f0ef99beb7fd06fd9aecbfd8eb73d2e9393742e','4cf7409e7733faba4ac705c88e2273b8e7af02c3','ee97be0fd5f28c4a550db46d70b46f9d9e52a934','88be578bd0fa017d0226b16df07bc52b6a94ac97','371ff67e69bca9bfca861c0539be2da7c964cf81'];
const data=paths.map((p,i)=>{const b=fs.readFileSync(path.join(root,p));if(crypto.createHash('sha1').update(`blob ${b.length}\0`).update(b).digest('hex')!==hashes[i])throw Error('Hash mismatch '+p);return b.toString().trim().split(/\r?\n/).map(x=>x.split(','))});
const [bus,gen,branch,load,...profiles]=data;
const area=Object.fromEntries(bus.slice(1).map(x=>[x[0],Number(x[10])-1]));
const gm=Object.fromEntries(gen.slice(1).map(x=>[x[0],x]));
const units=gen.slice(1).filter(x=>['Oil','Coal','NG','Nuclear'].includes(x[6])).map(x=>[area[x[1]],+x[10],+x[26],+x[27],+x[25]]);
const ties=branch.slice(1).filter(x=>area[x[1]]!==area[x[2]]).map(x=>[area[x[1]],area[x[2]],+x[6],+x[9],+x[10],x[0]]);
const n=load.length-1,l=load.slice(1).map(x=>x.slice(4).map(Number)),renew=Array.from({length:n},()=>[0,0,0]);
for(const p of profiles){if(p.length!==n+1)throw Error('rows');const ids=p[0].slice(4);for(let t=0;t<n;t++){if(p[t+1].slice(0,4).join()!==load[t+1].slice(0,4).join())throw Error('alignment');for(let j=0;j<ids.length;j++){let g=gm[ids[j]],v=+p[t+1][j+4];if(!g||!Number.isFinite(v)||v<0||v>+g[10])throw Error('profile');renew[t][area[g[1]]]+=v}}}
function copt(us){let p=new Float64Array(1);p[0]=1;for(let u of us){let c=u[1];if(c!==Math.floor(c))throw Error('nonint');let q=u[3]/(u[2]+u[3]),z=new Float64Array(p.length+c);for(let i=0;i<p.length;i++){z[i]+=p[i]*q;z[i+c]+=p[i]*(1-q)}p=z}return p}
const p=copt(units),cdf=[],moment=[];let s=0,m=0;for(let i=0;i<p.length;i++){s+=p[i];m+=p[i]*i;cdf[i]=s;moment[i]=m}const sum=x=>x.reduce((a,b)=>a+b,0);
function exact(scale){let e=0,h=0;for(let t=0;t<n;t++){let d=scale*sum(l[t])-sum(renew[t]);let k=Math.min(p.length-1,Math.ceil(d)-1);if(k>=0){h+=cdf[k];e+=d*cdf[k]-moment[k]}}return {eue:e,lole:h}}
let state=650703;function rnd(){state^=state<<13;state^=state>>>17;state^=state<<5;return ((state>>>0)+0.5)/4294967296}
function availDiff(diff,c,f,r){let q=f/(f+r),d=-Math.expm1(-(f+r)),up=rnd()>=q,t=0;while(t<n){let prob=up?q*d:(1-q)*d;let span=1+Math.floor(Math.log(rnd())/Math.log1p(-prob));let end=Math.min(n,t+span);if(up){diff[t]+=c;diff[end]-=c}t=end;up=!up}}
function mc(samples,scales){const out=scales.map(scale=>({scale,rows:[]}));for(let j=0;j<samples;j++){let gd=Array.from({length:3},()=>new Float64Array(n+1)),td=Array.from({length:3},()=>new Float64Array(n+1));for(let [a,c,mf,mr] of units)availDiff(gd[a],c,1/mf,1/mr);for(let [a,b,c,rate,dur] of ties)availDiff(td[a+b-1],c,rate/8760,1/dur);
let g=[0,0,0],tr=[0,0,0],metrics=scales.map(()=>[0,0,0,0,0,0]);for(let t=0;t<n;t++){for(let k=0;k<3;k++){g[k]+=gd[k][t];tr[k]+=td[k][t]}for(let i=0;i<scales.length;i++){let d=l[t].map((x,k)=>x*scales[i]-renew[t][k]-g[k]);let c=Math.max(0,sum(d)),iso=d.reduce((s,x)=>s+Math.max(0,x),0);let [a,b,z]=d,[ab,ac,bc]=tr;let net=Math.max(c,a-ab-ac,b-ab-bc,z-ac-bc,a+b-ac-bc,a+z-ab-bc,b+z-ab-ac);let row=metrics[i];row[0]+=c;row[1]+=c>1e-8;row[2]+=net;row[3]+=net>1e-8;row[4]+=iso;row[5]+=iso>1e-8;if(net+1e-8<c||net>iso+1e-8)throw Error('cut bound')}}for(let i=0;i<scales.length;i++)out[i].rows.push(metrics[i])}
return out.map(o=>({scale:o.scale,mean:o.rows[0].map((_,k)=>sum(o.rows.map(r=>r[k]))/samples),se:o.rows[0].map((_,k)=>{let a=o.rows.map(r=>r[k]),m=sum(a)/samples;return Math.sqrt(sum(a.map(x=>(x-m)**2))/(samples*(samples-1)))}),paired_network_penalty:{mean:sum(o.rows.map(r=>r[2]-r[0]))/samples,se:Math.sqrt(sum(o.rows.map(r=>r[2]-r[0]-(sum(o.rows.map(r=>r[2]-r[0]))/samples)).map(x=>x*x))/(samples*(samples-1)))}}))}
const scales=[1,1.15,1.25],results=mc(256,scales),exactResults=scales.map(scale=>({scale,...exact(scale)}));
const obj={n,exact:exactResults,results,seed:650703,samples:256};console.log(JSON.stringify(obj,null,2));
if(process.argv[3])fs.writeFileSync(process.argv[3],JSON.stringify(obj,null,2)+'\n');
