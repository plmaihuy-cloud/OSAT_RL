
"use strict";
const cfg={alpha:.05,ns:[1000,10000,100000],pis:[.05,.2,.4],thetas:[0,.25,.5,.75,1],reps:1000,audits:[2,4,8,12],seed:620261226};
const L=Math.log(2),cache=new Map();
function rng(s){let a=s>>>0;return()=>{a=(a+0x6D2B79F5)>>>0;let t=Math.imul(a^(a>>>15),1|a);t^=t+Math.imul(t^(t>>>7),61|t);return((t^(t>>>14))>>>0)/4294967296;};}
function c(m,rho=0){let t=(61-m)/m,age=0,h=0;for(let j=0;j<m;j++){h+=L*((age+t)**2-age**2)/3600;age=(age+t)*rho;}return[Math.exp(-L*m*t/60),Math.exp(-h)];}
function p(c,w){return 1+(c[0]-1)*w[0]+(c[1]-1)*w[1];}
function r(w,rho=0){let f=1-Math.exp(-L*(((rho*60+120)/60)**2-rho**2));return(.375*w[0]+.5*f*w[1])/(1-.5*(w[0]+w[1]));}
function clip(P,a,b,z){let o=[];for(let i=0;i<P.length;i++){let x=P[i],y=P[(i+1)%P.length],f=a*x[0]+b*x[1]-z,g=a*y[0]+b*y[1]-z,ix=f<=1e-12,iy=g<=1e-12;if(ix)o.push(x);if(ix!==iy){let t=f/(f-g);o.push([x[0]+t*(y[0]-x[0]),x[1]+t*(y[1]-x[1])]);}}return o;}
function tri(){return[[0,0],[1,0],[0,1]];}
function band(P,C,k,n,alpha){let h=Math.sqrt(Math.log(2/alpha)/(2*n)),lo=Math.max(0,k/n-h),hi=Math.min(1,k/n+h);return clip(clip(P,C[0]-1,C[1]-1,hi-1),1-C[0],1-C[1],1-lo);}
function bound(P){if(!P.length)return null;let lo=Infinity,hi=-Infinity,wl,wu;for(let w of P){let v=r(w);if(v<lo){lo=v;wl=w;}if(v>hi){hi=v;wu=w;}}return{lo,hi,wl,wu};}
function decide(b,e){return !b?"incompatible":b.hi<e-1e-12?"support":b.lo>e+1e-12?"reject":"unresolved";}
function audit(P){let b=bound(P),best=2,z=-1;if(!b)return best;for(let m of cfg.audits){let v=Math.abs(p(c(m),b.wu)-p(c(m),b.wl));if(v>z+1e-14){z=v;best=m;}}return best;}
function binom(n,p,u){if(n===0||p<=0)return 0;if(p>=1)return n;let key=n+":"+p.toPrecision(16),a=cache.get(key);if(!a){a=new Float64Array(n+1);let k=Math.floor((n+1)*p);a[k]=1;for(let j=k;j>0;j--)a[j-1]=a[j]*j/(n-j+1)*(1-p)/p;for(let j=k;j<n;j++)a[j+1]=a[j]*(n-j)/(j+1)*p/(1-p);let s=0;for(let v of a)s+=v;let z=0;for(let j=0;j<=n;j++){z+=a[j]/s;a[j]=z;}a[n]=1;if(cache.size>=32)cache.delete(cache.keys().next().value);cache.set(key,a);}let lo=0,hi=n;while(lo<hi){let m=(lo+hi)>>1;if(u<=a[m])hi=m;else lo=m+1;}return lo;}
function check(t,s){if(!t)throw Error(s);}
function tests(){check(Math.abs(c(1)[0]-.5)<1e-12,"exponential");check(Math.abs(c(1)[1]-.5)<1e-12,"Weibull");let b=bound(tri());check(b.lo===0&&Math.abs(b.hi-.9375)<1e-12,"extrema");let P=band(tri(),c(1),90000,100000,.025);check(P.length>0,"nonempty");b=bound(clip(clip(tri(),-.5,-.5,-.1),.5,.5,.1));check(Math.abs(b.lo-1/12)<1e-10&&Math.abs(b.hi-5/48)<1e-10,"sharp bounds");check(audit(P)===12,"audit");let u=rng(31),s=0;for(let j=0;j<10000;j++)s+=binom(100,.3,u());check(Math.abs(s/10000-30)<.2,"binomial mean");let v=0;b=bound(P);for(let x=0;x<=100;x++)for(let y=0;y<=100-x;y++){let w=[x/100,y/100];if(Math.abs(p(c(1),w)-.9)<=Math.sqrt(Math.log(80)/200000)+1e-12)v=Math.max(v,b.lo-r(w),r(w)-b.hi);}check(v<1e-10,"grid");check(clip(tri(),1,1,-1).length===0,"infeasible");return{passed:9,binomial_mean:s/10000,grid_violation:v};}
function run(){let checks=tests(),rows=[],paired=[],misspecification=[],id=0;const names=["repeat","fixed2","fixed12","random","witness","plugin","direct"];
for(let n of cfg.ns)for(let pi of cfg.pis)for(let theta of cfg.thetas){let w=[pi*(1-theta),pi*theta],truth=r(w),eps=pi*.5*.84375/(1-.5*pi),acc={},ds=0,ds2=0;id++;for(let name of names)acc[name]={support:0,reject:0,unresolved:0,incompatible:0,coverage:0,width:0,wrong_support:0,wrong_reject:0,m12:0};
for(let j=0;j<cfg.reps;j++){let U=rng(cfg.seed+id*1000003+j*97),u1=U(),u2=U(),u3=U(),u4=U(),u5=U(),k1=binom(n,p(c(1),w),u1),P=band(tri(),c(1),k1,n,.025),mw=audit(P),ww,fw;
for(let name of names){let b,d,m=name==="repeat"?1:name==="fixed2"?2:name==="fixed12"?12:name==="random"?cfg.audits[Math.floor(4*u3)]:mw;
if(name==="direct"){let N=Math.floor(2*n/3),a=binom(N,1-.5*pi,u4),f=binom(a,truth,u5),h=a?Math.sqrt(Math.log(40)/(2*a)):1;b={lo:Math.max(0,a?f/a-h:0),hi:Math.min(1,a?f/a+h:1)};d=decide(b,eps);}else{let k2=binom(n,p(c(m),w),u2);if(name==="plugin"){let ph=Math.max(0,Math.min(1,2*(1-k1/n))),C=c(m),y=Math.max(0,Math.min(ph,(k2/n-1+(1-C[0])*ph)/(C[1]-C[0])));b=null;d=r([ph-y,y])<=eps?"support":"reject";}else{b=bound(name==="repeat"?band(tri(),c(1),k1+k2,2*n,.05):band(P,c(m),k2,n,.025));d=decide(b,eps);}}
let a=acc[name];a[d]++;a.m12+=m===12;if(b){a.coverage+=truth>=b.lo-1e-10&&truth<=b.hi+1e-10;a.width+=b.hi-b.lo;}a.wrong_support+=d==="support"&&truth>eps+1e-10;a.wrong_reject+=d==="reject"&&truth<eps-1e-10;if(name==="witness")ww=b?b.hi-b.lo:1;if(name==="fixed2")fw=b?b.hi-b.lo:1;}let df=ww-fw;ds+=df;ds2+=df*df;}
for(let name of names){let a=acc[name];rows.push({n,pi,theta,truth,epsilon:eps,policy:name,replications:cfg.reps,...Object.fromEntries(Object.entries(a).map(([k,v])=>[k,name==="plugin"&&["coverage","width"].includes(k)?null:v/cfg.reps]))});}let mean=ds/cfg.reps;paired.push({n,pi,theta,difference:mean,se:Math.sqrt(Math.max(0,(ds2-cfg.reps*mean*mean)/(cfg.reps-1))/cfg.reps)});}
for(let n of cfg.ns){let truth=r([0,.2],1),eps=.09375,a={n,truth,epsilon:eps,support:0,reject:0,unresolved:0,incompatible:0,coverage:0,width:0};for(let j=0;j<cfg.reps;j++){let U=rng(cfg.seed+90000001+n+j*97),k1=binom(n,.9,U()),P=band(tri(),c(1),k1,n,.025),m=audit(P),k2=binom(n,p(c(m,1),[0,.2]),U()),b=bound(band(P,c(m),k2,n,.025));a[decide(b,eps)]++;if(b){a.coverage+=truth>=b.lo-1e-10&&truth<=b.hi+1e-10;a.width+=b.hi-b.lo;}}for(let k of["support","reject","unresolved","incompatible","coverage","width"])a[k]/=cfg.reps;misspecification.push(a);}
return{config:cfg,checks,rows,paired,misspecification,execution:"Executed in JavaScript binary64, using binomial aggregate counts; no individual controller trajectories."};}

if (typeof require !== "undefined" && require.main === module) {
 const fs=require("node:fs"),out=run();
 fs.mkdirSync("results",{recursive:true});
 fs.writeFileSync("results/results.json",JSON.stringify(out,null,2));
 const keys=Object.keys(out.rows[0]);
 fs.writeFileSync("results/summary.csv",[keys.join(","),...out.rows.map(r=>keys.map(k=>r[k]??"").join(","))].join("\n"));
 console.log(JSON.stringify({checks:out.checks,summary_rows:out.rows.length,misspecification:out.misspecification},null,2));
}

