/* Line Trial 사전 예측 보고서: 혼합물 회귀, 응고 해석, 판정, 화면 갱신, 시뮬레이션 */
const RUNS0=[
 {k:"A",p:[.14,.02,.02],h:16.40,n:5,hs:[16,16,16,16,18],crack:0,dent:0},
 {k:"B",p:[.02,.14,.02],h:14.00,n:5,hs:[10,15,15,15,15],crack:0,dent:0},
 {k:"C",p:[.02,.02,.14],h:8.50,n:6,hs:[7,12,8,9,10,5],crack:2,dent:0,memo:"너무 무름"},
 {k:"D",p:[.08,.08,.02],h:13.50,n:6,hs:[12,16,12,10,15,16],crack:0,dent:0},
 {k:"F",p:[.02,.08,.08],h:16.00,n:6,hs:[20,17,10,15,16,18],crack:3,dent:1},
 {k:"G",p:[.06,.06,.06],h:18.33,n:6,hs:[15,19,22,17,16,21],crack:1,dent:2},
 {k:"I",p:[.04,.10,.04],h:16.17,n:6,hs:[17,16,16,17,15,16],crack:0,dent:0},
 {k:"J",p:[.04,.04,.10],h:19.00,n:6,hs:[20,20,18,20,21,15],crack:6,dent:0,memo:"전부 크랙, 부러짐"},
 {k:"K",p:[.06,.06,.06],h:18.60,n:5,hs:[20,16,19,20,18],crack:1,dent:1},
 {k:"L",p:[.06,.06,.06],h:16.33,n:6,hs:[23,15,14,12,17,17],crack:1,dent:1},
 // 2026-11-23 추가 충진실험 (3차 모델용 변 1/3 지점 6점, 시료 7개씩, 핀홀은 7개 평균)
 {k:"M",p:[.10,.06,.02],h:17.71,n:7,hs:[18,20,19,16,18,17,16],crack:0,dent:0,memo:"다 깨끗"},
 {k:"N",p:[.06,.10,.02],h:16.00,n:7,hs:[17,15,16,15,16,17,16],crack:0,dent:1,memo:"옆면 함몰 1"},
 {k:"O",p:[.10,.02,.06],h:14.57,n:7,hs:[17,14,10,15,18,14,14],crack:2,dent:0,memo:"크랙 2"},
 {k:"P",p:[.06,.02,.10],h:17.43,n:7,hs:[16,20,16,18,15,19,18],crack:1,dent:2,memo:"함몰 2, 크랙 1, 부러짐 1"},
 {k:"R",p:[.02,.06,.10],h:14.57,n:7,hs:[12,13,14,15,15,17,16],crack:6,dent:0,memo:"크랙 6, 부러짐 1"},
 // 2026-11-24 재충진 (같은 조성 반복, 시료 10개씩)
 {k:"H",p:[.10,.04,.04],h:18.30,n:10,hs:[19,20,18,20,17,17,18,18,18,18],crack:2,dent:0,memo:"11/24 충진. 크랙 2, 부러짐 1"},
 {k:"E",p:[.08,.02,.08],h:16.00,n:10,hs:[16,17,16,16,16,16,16,16,15,16],crack:0,dent:0,memo:"11/24 충진. 부러짐 7"},
 {k:"Q",p:[.02,.10,.06],h:16.20,n:10,hs:[17,17,17,16,16,16,16,16,16,15],crack:0,dent:0,memo:"11/24 충진. 부러짐 1"},
];
let RUNS=RUNS0.map(r=>Object.assign({},r,{p:[...r.p]}));
try{const sv=localStorage.getItem('ltpred_runs_v13');if(sv){const arr=JSON.parse(sv);if(Array.isArray(arr)&&arr.length>=3)RUNS=arr;}}catch(e){}
const TOTAL=0.18, LO=0.02, RANGE=TOTAL-3*LO; // 의사성분 변환: x=(p-0.02)/0.12
const NAMES=["왁스 A","왁스 B","왁스 C"];
const toX=p=>p.map(v=>(v-LO)/RANGE);

/* ===== Scheffé 모델 항 ===== */
const MODELS={
  lin:{name:"1차",terms:x=>{const[a,b,c]=x;return[a,b,c]},df:3},
  quad:{name:"2차",terms:x=>{const[a,b,c]=x;return[a,b,c,a*b,a*c,b*c]},df:6},
  sc:{name:"특수 3차",terms:x=>{const[a,b,c]=x;return[a,b,c,a*b,a*c,b*c,a*b*c]},df:7},
  fc:{name:"3차",terms:x=>{const[a,b,c]=x;return[a,b,c,a*b,a*c,b*c,a*b*(a-b),a*c*(a-c),b*c*(b-c),a*b*c]},df:10},
  sq:{name:"특수 4차",terms:x=>{const[a,b,c]=x;return[a,b,c,a*b,a*c,b*c,a*a*b*c,a*b*b*c,a*b*c*c]},df:9},
};
// 핀홀 값이 입력된 줄만 예측식에 사용 (빈 칸 = 미측정)
const isMeas=r=>r.h!=null&&r.h!==''&&isFinite(+r.h);
const meas=()=>RUNS.filter(isMeas);
// 설계행렬 랭크 (수정 그람-슈미트 2회). 항 수와 같아야 그 모델을 추정할 수 있음
function rankOf(X){
  if(!X.length)return 0; const m=X[0].length,Q=[]; let r=0;
  for(let j=0;j<m;j++){let v=X.map(row=>row[j]); const n0=Math.hypot(...v); if(n0<1e-12)continue;
    for(let pass=0;pass<2;pass++)for(const q of Q){const d=v.reduce((s,x,i)=>s+x*q[i],0); v=v.map((x,i)=>x-d*q[i]);}
    const n1=Math.hypot(...v); if(n1>1e-7*n0){Q.push(v.map(x=>x/n1));r++;}}
  return r;
}
const designOf=(key,runs)=>runs.map(r=>MODELS[key].terms(toX(r.p)));
function canFit(key,runs){runs=runs||meas();const p=MODELS[key].df;return runs.length>=p&&rankOf(designOf(key,runs))===p;}
function solve(A,b){ // 가우스 소거 (정규방정식)
  const n=A.length, M=A.map((r,i)=>[...r,b[i]]);
  for(let i=0;i<n;i++){let p=i;for(let r=i+1;r<n;r++)if(Math.abs(M[r][i])>Math.abs(M[p][i]))p=r;[M[i],M[p]]=[M[p],M[i]];
    const d=M[i][i]||1e-12;for(let r=0;r<n;r++){if(r===i)continue;const f=M[r][i]/d;for(let c=i;c<=n;c++)M[r][c]-=f*M[i][c];}}
  return M.map((r,i)=>r[n]/(r[i]||1e-12));
}
function lstsq(X,y){
  const m=X[0].length,A=Array.from({length:m},()=>Array(m).fill(0)),b=Array(m).fill(0);
  X.forEach((row,i)=>{for(let j=0;j<m;j++){b[j]+=row[j]*y[i];for(let k=0;k<m;k++)A[j][k]+=row[j]*row[k];}});
  return solve(A,b);
}
function distinctPts(){const set=new Set(meas().map(r=>r.p.map(v=>v.toFixed(4)).join(',')));return set.size;}
function wantModel(){const el=document.getElementById('mSel');return el?el.value:'auto';}
// 자동: 3차(Full cubic)를 추정할 수 있으면 3차, 아직 못 하면 추정 가능한 모델 중 조정 R²가 가장 높은 것
function adjR2(key){const RS=meas(),n=RS.length,p=MODELS[key].df;if(n<=p)return -Infinity;const f=fitKey(key,RS),m=f.y.reduce((a,v)=>a+v,0)/n;
  const sst=f.y.reduce((s,v)=>s+(v-m)**2,0),sse=f.y.reduce((s,v,i)=>s+(v-dot(f.X[i],f.b))**2,0);return sst>0?1-(sse/sst)*(n-1)/(n-p):-Infinity;}
function pickModel(){
  const want=wantModel(), n=meas().length, ok=k=>canFit(k)&&n>MODELS[k].df;
  if(want!=='auto'&&ok(want))return want;
  if(ok('fc'))return 'fc';
  let best='lin',bv=-Infinity;['sq','sc','quad','lin'].forEach(k=>{if(k==='lin'||ok(k)){const v=adjR2(k);if(v>bv){bv=v;best=k;}}});
  return best;
}
function fit(key){
  key=key||pickModel();
  const RS=meas();
  const M=MODELS[key], X=RS.map(r=>M.terms(toX(r.p)));
  const qKey=canFit("quad",RS)?"quad":"lin";
  const yh=RS.map(r=>+r.h), yc=RS.map(r=>r.crack/(r.n||6)), yd=RS.map(r=>r.dent/(r.n||6));
  const Xq=RS.map(r=>MODELS[qKey].terms(toX(r.p))); // 발생률은 2차 모델 (외삽 안정), 데이터 부족 시 1차
  const bh=lstsq(X,yh), bc=lstsq(Xq,yc), bd=lstsq(Xq,yd);
  const RT=RS.filter(r=>r.tear!=null&&r.tear!==''), tKey=RT.length>=6&&rankOf(designOf('quad',RT))===6?'quad':RT.length>=3&&rankOf(designOf('lin',RT))===3?'lin':null;
  const bt=tKey?lstsq(designOf(tKey,RT),RT.map(r=>r.tear/(r.n||6))):null;
  const ph=X.map(r=>dot(r,bh)); const sse=yh.reduce((s,v,i)=>s+(v-ph[i])**2,0), mean=yh.reduce((a,b)=>a+b)/yh.length;
  let Ci=null; if(RS.length>M.df){try{const m=M.df,A=Array.from({length:m},()=>Array(m).fill(0));X.forEach(row=>{for(let j=0;j<m;j++)for(let k=0;k<m;k++)A[j][k]+=row[j]*row[k];});Ci=inv(A);}catch(e){Ci=null;}}
  const nR=RS.length, sst=yh.reduce((s,v)=>s+(v-mean)**2,0), nres=Math.max(nR-M.df,1);
  const r2=sst>0?1-sse/sst:0, adj=nR-M.df>0?1-(1-r2)*(nR-1)/(nR-M.df):NaN;
  return {key,M,qKey,bh,bc,bd,bt,tKey,Ci,s2:nR>M.df?sse/(nR-M.df):null,r2,adj,rmse:Math.sqrt(sse/nR),se:Math.sqrt(sse/nres),pred:ph,dfRes:nR-M.df,n:nR,d:distinctPts(),want:wantModel()};
}
const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
const cl=(v,a=0,b=1)=>Math.max(a,Math.min(b,v));
function predict(F,p){const x=toX(p),t=F.M.terms(x),tq=MODELS[F.qKey].terms(x);
  let sh=null; if(F.Ci&&F.s2!=null){let lev=0;for(let j=0;j<t.length;j++)for(let k=0;k<t.length;k++)lev+=t[j]*F.Ci[j][k]*t[k];sh=Math.sqrt(F.s2*(1+Math.max(lev,0)));} // 새 배치 평균에 대한 예측 표준오차
  return {sh,h:dot(t,F.bh),crack:cl(dot(tq,F.bc)),dent:cl(dot(tq,F.bd)),tear:F.bt?cl(dot(MODELS[F.tKey].terms(x),F.bt)):null};}

/* ===== 판정 ===== */
const PIN_WARN=0.25, PIN_BAD=0.60;
const tcdf=(t,df)=>{const p=pT(Math.abs(t),df)/2;return t>=0?1-p:p;};
const CR_OK=0.10, CR_WARN=0.25; // 발생률 기준: 10% 미만 양호, 25% 이상 부적합
function jmode(){const el=document.getElementById('jMode');return el?el.value:'count';}
function jn(){const el=document.getElementById('jN');return Math.max(1,+(el?el.value:6)||6);}
// 발생률 v(0~1)를 판정 등급으로: 비율 방식은 10%/25%, 개수 방식은 v×n이 0.5/1.5개
function riskClass(v){
  if(jmode()==='count'){const c=v*jn();return c>=1.5?"bad":c>=0.5?"warn":"ok";}
  return v>=CR_WARN?"bad":v>=CR_OK?"warn":"ok";
}
function riskText(v){return jmode()==='count'?`예측 발생률 ${(v*100).toFixed(0)}% (시료 ${jn()}개 중 약 ${(v*jn()).toFixed(1)}개)`:`예측 발생률 ${(v*100).toFixed(0)}%`;}
function judge(pr,L,E){
  const use=Math.max(L-E,1), intr=Math.max(pr.h-E,0), ratio=intr/use, hLim=E+use/3;
  const hOK=ratio<=1/3+1e-9; // 내부 높이 기준(참고)
  const pinOK=hOK; // 핀홀 판정: 예측 높이가 허용선(사용부 1/3) 이하면 적합
  const pinWhy=pinOK?"허용 기준 이내":"허용 기준 초과";
  const risk=Math.max(pr.crack,pr.dent);
  const rc=riskClass(risk);
  // 예측 오차를 감안해 새 배치의 핀홀 평균이 허용 한계를 넘을 확률 (t 분포). 25% 미만 적합, 60% 미만 불확실, 그 이상 부적합
  const pinP=(pr.sh>0&&F.dfRes>0)?1-tcdf((hLim-pr.h)/pr.sh,F.dfRes):(pinOK?0:1);
  const pinCls=pinOK?"ok":"bad";
  let cls,label;
  if(pinCls==="bad"||rc==="bad"){cls="bad";label="부적합";}
  else if(pinCls==="warn"||rc==="warn"){cls="warn";label="조건부";}
  else{cls="ok";label="적합";}
  return {cls,label,use,intr,ratio,hLim,pinOK,hOK,pinWhy,pinP,pinCls,rc,risk};
}

/* ===== 통계 진단: 분포 함수, 역행렬, ANOVA, LOOCV ===== */
function lgamma(x){const g=7,c=[0.99999999999980993,676.5203681218851,-1259.1392167224028,771.32342877765313,-176.61502916214059,12.507343278686905,-0.13857109526572012,9.9843695780195716e-6,1.5056327351493116e-7];
  if(x<0.5)return Math.log(Math.PI/Math.sin(Math.PI*x))-lgamma(1-x);x-=1;let a=c[0];const t=x+g+0.5;for(let i=1;i<g+2;i++)a+=c[i]/(x+i);return 0.5*Math.log(2*Math.PI)+(x+0.5)*Math.log(t)-t+Math.log(a);}
function betacf(a,b,x){const MAXIT=200,EPS=3e-12,FPMIN=1e-300;let qab=a+b,qap=a+1,qam=a-1,c=1,d=1-qab*x/qap;if(Math.abs(d)<FPMIN)d=FPMIN;d=1/d;let h=d;
  for(let m=1;m<=MAXIT;m++){const m2=2*m;let aa=m*(b-m)*x/((qam+m2)*(a+m2));d=1+aa*d;if(Math.abs(d)<FPMIN)d=FPMIN;c=1+aa/c;if(Math.abs(c)<FPMIN)c=FPMIN;d=1/d;h*=d*c;
    aa=-(a+m)*(qab+m)*x/((a+m2)*(qap+m2));d=1+aa*d;if(Math.abs(d)<FPMIN)d=FPMIN;c=1+aa/c;if(Math.abs(c)<FPMIN)c=FPMIN;d=1/d;const del=d*c;h*=del;if(Math.abs(del-1)<EPS)break;}return h;}
function ibeta(a,b,x){if(x<=0)return 0;if(x>=1)return 1;const bt=Math.exp(lgamma(a+b)-lgamma(a)-lgamma(b)+a*Math.log(x)+b*Math.log(1-x));return x<(a+1)/(a+b+2)?bt*betacf(a,b,x)/a:1-bt*betacf(b,a,1-x)/b;}
const pF=(F,d1,d2)=>(F<=0||!isFinite(F))?1:ibeta(d2/2,d1/2,d2/(d2+d1*F));
const pT=(t,df)=>ibeta(df/2,0.5,df/(df+t*t));
function inv(A){const n=A.length,out=Array.from({length:n},()=>Array(n).fill(0));for(let j=0;j<n;j++){const e=Array(n).fill(0);e[j]=1;const col=solve(A.map(r=>[...r]),e);for(let i=0;i<n;i++)out[i][j]=col[i];}return out;}
function fitKey(key,runs){const M=MODELS[key],X=runs.map(r=>M.terms(toX(r.p))),y=runs.map(r=>+r.h);const b=lstsq(X,y);return {b,X,y,M};}
function diag(key){
  const runs=meas(),n=runs.length,M=MODELS[key],p=M.df;
  const {b,X,y}=fitKey(key,runs);const pred=X.map(r=>dot(r,b));
  const mean=y.reduce((a,v)=>a+v,0)/n, sst=y.reduce((s,v)=>s+(v-mean)**2,0), sse=y.reduce((s,v,i)=>s+(v-pred[i])**2,0);
  const dfRes=n-p; const r2=sst>0?1-sse/sst:0; const adj=dfRes>0?1-(1-r2)*(n-1)/dfRes:NaN;
  // 순수 오차: 같은 조성 그룹
  const grp={};runs.forEach((r,i)=>{const k=r.p.map(v=>v.toFixed(4)).join(',');(grp[k]=grp[k]||[]).push(i);});
  let sspe=0,dfpe=0;Object.values(grp).forEach(ix=>{if(ix.length<2)return;const m=ix.reduce((a,i)=>a+y[i],0)/ix.length;ix.forEach(i=>sspe+=(y[i]-m)**2);dfpe+=ix.length-1;});
  const sslof=Math.max(sse-sspe,0), dflof=dfRes-dfpe;
  const Flof=(dflof>0&&dfpe>0&&sspe>0)?(sslof/dflof)/(sspe/dfpe):NaN, plof=isFinite(Flof)?pF(Flof,dflof,dfpe):NaN;
  const Fm=(dfRes>0&&sse>0)?((sst-sse)/(p-1))/(sse/dfRes):NaN, pm=isFinite(Fm)?pF(Fm,p-1,dfRes):NaN;
  // LOOCV (런 단위): 제거 후 서로 다른 조성이 항 수 미만이면 계산 불가
  let press=0,ok=true;
  for(let i=0;i<n;i++){const sub=runs.filter((_,j)=>j!==i);if(!canFit(key,sub)){ok=false;break;}
    const f=fitKey(key,sub);const yh=dot(M.terms(toX(runs[i].p)),f.b);if(!isFinite(yh)||Math.abs(yh)>1e3){ok=false;break;}press+=(y[i]-yh)**2;}
  const q2=ok&&sst>0?1-press/sst:NaN;
  // 계수 표준오차·t·p
  let se=null,tv=null,pv=null;
  if(dfRes>0){const mse=sse/dfRes;const A=Array.from({length:p},()=>Array(p).fill(0));X.forEach(row=>{for(let j=0;j<p;j++)for(let k=0;k<p;k++)A[j][k]+=row[j]*row[k];});
    try{const C=inv(A);se=b.map((_,j)=>Math.sqrt(Math.max(mse*C[j][j],0)));tv=b.map((v,j)=>se[j]>0?v/se[j]:NaN);pv=tv.map(t=>isFinite(t)?pT(t,dfRes):NaN);}catch(e){}}
  return {key,name:M.name,p,n,dfRes,r2,adj,rmse:Math.sqrt(sse/n),sse,sspe,dfpe,sslof,dflof,Flof,plof,Fm,pm,q2,press,b,se,tv,pv};
}
const TERMN={lin:["A","B","C"],quad:["A","B","C","AB","AC","BC"],sc:["A","B","C","AB","AC","BC","ABC"],fc:["A","B","C","AB","AC","BC","AB(A−B)","AC(A−C)","BC(B−C)","ABC"],sq:["A","B","C","AB","AC","BC","A²BC","AB²C","ABC²"]};
function paintDiag(){
  const f3=v=>isFinite(v)?v.toFixed(3):"–", f2=v=>isFinite(v)?v.toFixed(2):"–", fp=v=>!isFinite(v)?"–":v<0.001?"<0.001":v.toFixed(3);
  const all=["lin","quad","sc","fc","sq"], keys=all.filter(k=>canFit(k));
  const D=keys.map(k=>diag(k));
  let rows=D.map(d=>`<tr${d.key===F.key?' style="font-weight:700"':''}><td>${d.name}${d.key===F.key?' (사용 중)':''}</td><td class="num">${d.p}</td><td class="num">${d.dfRes}</td><td class="num">${f3(d.r2)}</td><td class="num">${f3(d.adj)}</td><td class="num">${f3(d.q2)}</td><td class="num">${f2(d.rmse)}</td><td class="num">${isFinite(d.Fm)?f2(d.Fm)+" ("+fp(d.pm)+")":"–"}</td><td class="num">${isFinite(d.Flof)?f2(d.Flof)+" ("+fp(d.plof)+")":"–"}</td></tr>`).join('');
  all.filter(k=>!keys.includes(k)).forEach(k=>{const rk=rankOf(designOf(k,meas()));rows+=`<tr><td>${MODELS[k].name}</td><td class="num">${MODELS[k].df}</td><td colspan="7">추정 불가: 설계행렬 랭크 ${rk} / ${MODELS[k].df}. 현재 조성 배치로는 항 ${MODELS[k].df-rk}개를 구분할 수 없음</td></tr>`;});
  $('anovaTbl').innerHTML=`<tr><th>모델</th><th>항 수</th><th>잔차 df</th><th>R²</th><th>조정 R²</th><th>예측 R² (LOOCV)</th><th>RMSE mm</th><th>모델 F (p)</th><th>적합 결여 F (p)</th></tr>`+rows;
  const cur=D.find(d=>d.key===F.key);
  const pe=cur&&cur.dfpe>0?`같은 조성 반복 배치 간 SD ${Math.sqrt(cur.sspe/cur.dfpe).toFixed(2)} mm (반복 df ${cur.dfpe})`:`반복 런이 없어 순수 오차·적합 결여를 계산할 수 없습니다`;
  const tight=cur&&distinctPts()-1<=cur.p?` LOOCV에서 런을 하나 빼면 서로 다른 조성 수가 항 수와 같아져 예측 R²가 불안정합니다(참고값).`:'';
  const warn=tight+(cur&&isFinite(cur.q2)&&cur.r2-cur.q2>0.3?` 예측 R²가 R²보다 ${(cur.r2-cur.q2).toFixed(2)} 낮아 과적합 가능성이 있습니다. 설계점을 추가하거나 낮은 차수를 쓰세요.`:(cur&&!isFinite(cur.q2)?` 사용 중인 모델은 런을 하나 빼면 항 수보다 조성이 적어져 LOOCV를 계산할 수 없습니다(설계점 추가 필요).`:''));
  let sa=''; {const g={};meas().forEach(r=>{const k=r.p.map(v=>v.toFixed(4)).join(',');(g[k]=g[k]||[]).push(r);});
    const grp=Object.values(g), all=meas(), N=all.length, gm=all.reduce((a,r)=>a+ +r.h,0)/N; let ssb=0,sspe=0,sw=0,dfw=0;
    grp.forEach(rs=>{const m=rs.reduce((a,r)=>a+ +r.h,0)/rs.length;ssb+=rs.length*(m-gm)**2;rs.forEach(r=>sspe+=(+r.h-m)**2);});
    all.forEach(r=>{if(Array.isArray(r.hs)&&r.hs.length>1){const m=r.hs.reduce((a,v)=>a+v,0)/r.hs.length;r.hs.forEach(v=>sw+=(v-m)**2);dfw+=r.hs.length-1;}});
    const d1=grp.length-1,d2=N-grp.length;
    if(d1>0&&d2>0&&sspe>0){const Fv=(ssb/d1)/(sspe/d2),pv=pF(Fv,d1,d2);
      sa=` 조성 효과(배치 평균 기준, 반복 배치 간 변동과 비교): F ${Fv.toFixed(2)}, p ${pv<0.001?'<0.001':pv.toFixed(2)} (${pv<0.05?'조성에 따라 유의하게 다름':'조성 간 차이가 반복 배치 간 차이보다 크다고 볼 수 없음'}).`+(dfw>0?` 같은 배치 안 시료 간 SD ${Math.sqrt(sw/dfw).toFixed(2)} mm.`:'');}}
  $('anovaNote').textContent=pe+'.'+warn+sa;
  if(cur&&cur.se){const nm=TERMN[cur.key];$('coefTbl').innerHTML=`<tr><th>항 (의사성분)</th><th>계수</th><th>표준오차</th><th>t</th><th>p</th></tr>`+cur.b.map((v,j)=>`<tr${isFinite(cur.pv[j])&&cur.pv[j]<0.05?' style="font-weight:700"':''}><td>${nm[j]}</td><td class="num">${v.toFixed(2)}</td><td class="num">${f2(cur.se[j])}</td><td class="num">${f2(cur.tv[j])}</td><td class="num">${fp(cur.pv[j])}</td></tr>`).join('');}
  else $('coefTbl').innerHTML='';
}


const $=id=>document.getElementById(id);
let F=fit(), lastVerdict=null;
const state={w:[12,4,2],L:30,E:8};

function drawStick(pr,J,L,E){
  const svg=$("svg"),W=200,H=340; svg.innerHTML="";
  const sc=Math.min(250/L,5), sh=L*sc, sw=46, cx=96, top=36, bot=top+sh, Lx=cx-sw/2, Rx=cx+sw/2;
  const n=(t,a)=>{const e=document.createElementNS("http://www.w3.org/2000/svg",t);for(const k in a)e.setAttribute(k,a[k]);svg.appendChild(e);return e;};
  const tx=(x,y,s,o={})=>{const e=n("text",{x,y,"font-size":o.fs||10.5,fill:o.fill||"var(--muted)","text-anchor":o.ta||"start","font-weight":o.fw||500,"font-family":"inherit"});e.textContent=s;return e;};
  // 용기 (매입부를 감싸는 벽)
  n("rect",{x:Lx-9,y:bot-E*sc-4,width:sw+18,height:E*sc+12,rx:2,fill:"var(--emb)",stroke:"var(--rule)"});
  // 스틱 본체
  n("rect",{x:Lx,y:top,width:sw,height:sh,rx:3,fill:"var(--panel2)",stroke:"var(--ink)","stroke-width":1.2});
  // 매입부 경계
  n("line",{x1:Lx,y1:bot-E*sc,x2:Rx,y2:bot-E*sc,stroke:"var(--ink)","stroke-dasharray":"3 2"});
  // 허용선
  const yLim=bot-J.hLim*sc;
  n("line",{x1:Lx-14,y1:yLim,x2:Rx+14,y2:yLim,stroke:"var(--ok)","stroke-width":1.5});
  tx(Rx+16,yLim+3.5,"허용",{fill:"var(--ok)",fs:10,fw:700});
  // 핀홀 (바닥에서 위로)
  const ph=Math.max(0,Math.min(pr.h,L))*sc, pw=Math.min(sw*.42,18);
  const pc=J.pinOK?"var(--ok)":"var(--bad)";
  if(ph>0){n("path",{d:`M${cx-pw/2} ${bot-1} L${cx-pw*.35} ${bot-ph+6} Q${cx} ${bot-ph-2} ${cx+pw*.35} ${bot-ph+6} L${cx+pw/2} ${bot-1} Z`,fill:pc,"fill-opacity":.35,stroke:pc,"stroke-width":1.2});}
  // 치수선
  const ax=Lx-26;
  n("line",{x1:ax,y1:top,x2:ax,y2:bot,stroke:"var(--muted)"});
  n("line",{x1:ax-3,y1:top,x2:ax+3,y2:top,stroke:"var(--muted)"});n("line",{x1:ax-3,y1:bot,x2:ax+3,y2:bot,stroke:"var(--muted)"});
  tx(ax-5,(top+bot)/2+4,`${L}`,{ta:"end"});
  tx(ax-5,bot-E*sc/2+4,`매입부 ${E}`,{ta:"end",fs:9.5});
  tx(cx,top-12,"사용부",{ta:"middle",fill:"var(--ink)",fw:700});
  tx(cx,bot+24,`핀홀 ${pr.h.toFixed(1)} mm`,{ta:"middle",fill:pc,fw:700});
  tx(cx,bot+38,`사용부 침입 ${J.intr.toFixed(1)} mm`,{ta:"middle",fs:10});
}

const cssVar=v=>getComputedStyle(document.documentElement).getPropertyValue(v).trim();
function bary(p){ // 의사성분 → 삼각 좌표 (상단: 왁스 A, 좌하: 왁스 B, 우하: 왁스 C)
  const [a,b,c]=toX(p);return {x:0.5*a+1.0*c,y:a};
}
function drawTernary(pcur,L,E){
  const cv=$("tern"),ctx=cv.getContext("2d"),W=cv.width,H=cv.height;
  const pad=38, tw=W-2*pad, th=tw*Math.sqrt(3)/2, oy=H-pad-20, ox=pad;
  const toPx=(xb,yb)=>({px:ox+xb*tw, py:oy-yb*th});
  const C={ok:cssVar("--ok-bg"),warn:cssVar("--warn-bg"),bad:cssVar("--bad-bg"),okL:cssVar("--ok"),warnL:cssVar("--warn"),badL:cssVar("--bad"),ink:cssVar("--ink"),muted:cssVar("--muted"),panel:cssVar("--panel")};
  ctx.clearRect(0,0,W,H);
  // 격자 평가
  const N=90; let best={found:false,p:null,pr:null,score:1e9};
  const cell=tw/N, HV=[], PX=[]; let hmin=1e9,hmax=-1e9;
  for(let i=0;i<=N;i++)for(let j=0;j<=N-i;j++){
    const a=i/N,b=j/N,c=1-a-b; if(c<-1e-9)continue;
    const p=[LO+a*RANGE,LO+b*RANGE,LO+c*RANGE], pr=predict(F,p), J=judge(pr,L,E);
    const {px,py}=toPx(0.5*a+c,a);
    (HV[i]=HV[i]||[])[j]=pr.h; (PX[i]=PX[i]||[])[j]=[px,py]; hmin=Math.min(hmin,pr.h); hmax=Math.max(hmax,pr.h);
    ctx.fillStyle=C[J.cls]; ctx.fillRect(px-cell*.55,py-cell*.55,cell*1.1,cell*1.1);
    if(J.cls==="ok"&&pr.h<best.score){best={found:true,p,pr,J,score:pr.h,alt:best.alt};}
    if(J.rc!=="bad"&&(!best.alt||J.pinP<best.alt.J.pinP))best.alt={p,pr,J};
  }
  // 핀홀 높이 등고선 (격자 삼각형마다 선형 보간)
  const segsAt=lv=>{const out=[];
    const tri=(n1,n2,n3)=>{const P=[n1,n2,n3].map(([i,j])=>({v:HV[i][j],x:PX[i][j][0],y:PX[i][j][1]})), pts=[];
      for(let e=0;e<3;e++){const A=P[e],B=P[(e+1)%3]; if((A.v-lv)*(B.v-lv)<0){const t=(lv-A.v)/(B.v-A.v);pts.push([A.x+t*(B.x-A.x),A.y+t*(B.y-A.y)]);}}
      if(pts.length===2)out.push(pts);};
    for(let i=0;i<N;i++)for(let j=0;j<N-i;j++){tri([i,j],[i+1,j],[i,j+1]); if(i+j<N-1)tri([i+1,j],[i,j+1],[i+1,j+1]);}
    return out;};
  const span=hmax-hmin, step=span<=3?0.5:span<=8?1:span<=16?2:span<=40?5:10, labels=[];
  const drawLevel=(lv,bold)=>{const sg=segsAt(lv); if(!sg.length)return;
    ctx.save();ctx.strokeStyle=bold?C.badL:C.ink;ctx.globalAlpha=bold?1:.5;ctx.lineWidth=bold?2.2:1;ctx.lineCap="round";ctx.beginPath();
    sg.forEach(([p,q])=>{ctx.moveTo(p[0],p[1]);ctx.lineTo(q[0],q[1]);});ctx.stroke();ctx.restore();
    // 라벨: 다른 라벨·실험점과 가장 먼 선분 위에
    const busy=labels.concat(RUNS.map(r=>{const b=bary(r.p),t=toPx(b.x,b.y);return [t.px,t.py];}));
    let bestS=null,bestD=-1; sg.forEach(([p,q])=>{const mx=(p[0]+q[0])/2,my=(p[1]+q[1])/2;let d=1e9;busy.forEach(b=>{d=Math.min(d,Math.hypot(b[0]-mx,b[1]-my));});if(d>bestD){bestD=d;bestS=[mx,my];}});
    if(bestS&&bestD>16){labels.push(bestS);const t=bold?`허용 ${lv.toFixed(1)}`:(step<1?lv.toFixed(1):String(lv));
      ctx.font=(bold?"700 ":"600 ")+"10.5px Noto Sans KR, Malgun Gothic, sans-serif";const w=ctx.measureText(t).width+6;
      ctx.fillStyle=C.panel;ctx.globalAlpha=.88;ctx.fillRect(bestS[0]-w/2,bestS[1]-7,w,14);ctx.globalAlpha=1;
      ctx.fillStyle=bold?C.badL:C.ink;ctx.textAlign="center";ctx.fillText(t,bestS[0],bestS[1]+4);}};
  const hLimC=E+Math.max(L-E,1)/3;
  drawLevel(hLimC,true);
  for(let lv=Math.ceil(hmin/step)*step;lv<=hmax;lv+=step){if(Math.abs(lv-hLimC)>step*0.25)drawLevel(+lv.toFixed(2),false);}
  // 외곽 삼각형 + 눈금
  ctx.strokeStyle=C.muted;ctx.lineWidth=1.2;ctx.beginPath();
  const A=toPx(0.5,1),B=toPx(0,0),Cc=toPx(1,0);ctx.moveTo(A.px,A.py);ctx.lineTo(B.px,B.py);ctx.lineTo(Cc.px,Cc.py);ctx.closePath();ctx.stroke();
  ctx.font="600 12px Noto Sans KR, Malgun Gothic, sans-serif";ctx.fillStyle=C.ink;ctx.textAlign="center";
  ctx.fillText("왁스 A 14%",A.px,A.py-12);ctx.textAlign="left";ctx.fillText("왁스 B 14%",B.px-6,B.py+18);ctx.textAlign="right";ctx.fillText("왁스 C 14%",Cc.px+6,Cc.py+18);
  ctx.font="11px Noto Sans KR, Malgun Gothic, sans-serif";ctx.fillStyle=C.muted;ctx.textAlign="center";
  ctx.fillText("각 꼭짓점이 해당 왁스 14%, 맞은편 변이 2%",W/2,H-4);
  // DOE 점
  ctx.font="700 11px Noto Sans KR, Malgun Gothic, sans-serif";
  RUNS.forEach(r=>{const {x,y}=bary(r.p);const {px,py}=toPx(x,y);
    const same=RUNS.filter(q=>q.p.every((v,i)=>Math.abs(v-r.p[i])<1e-6)), off=[(same.indexOf(r)-(same.length-1)/2)*17,0];
    ctx.fillStyle=C.panel;ctx.beginPath();ctx.arc(px+off[0],py+off[1],8,0,Math.PI*2);ctx.fill();ctx.strokeStyle=C.ink;ctx.lineWidth=1;ctx.setLineDash(isMeas(r)?[]:[2,2]);ctx.stroke();ctx.setLineDash([]);
    ctx.fillStyle=C.ink;ctx.textAlign="center";ctx.font=(r.k.length>1?"700 9px":"700 11px")+" Noto Sans KR, Malgun Gothic, sans-serif";ctx.fillText(r.k,px+off[0],py+off[1]+4);});
  // 권장점
  {const b=best.found?best:best.alt;if(b){const {x,y}=bary(b.p);const {px,py}=toPx(x,y);ctx.fillStyle=best.found?C.okL:C.warnL;star(ctx,px,py,8);}}
  // 현재점
  const cp=bary(pcur);const {px,py}=toPx(cl(cp.x),cl(cp.y));
  ctx.beginPath();ctx.arc(px,py,7,0,Math.PI*2);ctx.lineWidth=2.5;ctx.strokeStyle=C.ink;ctx.stroke();ctx.lineWidth=1.5;ctx.strokeStyle=C.panel;ctx.stroke();
  cv._map={toP:(mx,my)=>{const xb=(mx-ox)/tw, yb=(oy-my)/th; const a=yb, c=xb-0.5*a, b=1-a-c; if(a<-0.02||b<-0.02||c<-0.02)return null;
    const s=[a,b,c].map(v=>cl(v)); const t=s[0]+s[1]+s[2]; return s.map(v=>LO+v/t*RANGE);}};
  return best;
}
function star(ctx,x,y,r){ctx.beginPath();for(let i=0;i<10;i++){const rr=i%2?r*.45:r,a=-Math.PI/2+i*Math.PI/5;ctx.lineTo(x+rr*Math.cos(a),y+rr*Math.sin(a));}ctx.closePath();ctx.fill();}
$("tern").addEventListener("click",e=>{const cv=$("tern"),rc=cv.getBoundingClientRect();const mx=(e.clientX-rc.left)*cv.width/rc.width,my=(e.clientY-rc.top)*cv.height/rc.height;const p=cv._map&&cv._map.toP(mx,my);if(!p)return;state.w=p.map(v=>+(v*100).toFixed(1));syncInputs();calc();});


function mps(){return [+$('mp1').value||84,+$('mp2').value||88,+$('mp3').value||75];}
function cond(prefix){const g=id=>+$(id).value;return {Tfill:g(prefix+'Fill'),tSlow:g(prefix+'Slow'),Tcold:g(prefix+'ColdT'),tCold:g(prefix+'Cold'),Troom:g(prefix+'Room')};}
const PI=Math.PI;
function physParams(c){
  return Object.assign({dia:26,wall:1.0,hRoom:10,hCold:25,mp:mps(),lh:[180,180,180],sh:[12,12,12],k:0.16,rho:900,cps:1700,cpl:2100,width:20,oilB:0.07,kb:+$('pKb').value||1,Tamb:c.Troom},c);
}
function bulkProps(P,p){
  const wsum=p[0]+p[1]+p[2];
  const Tlq=(p[0]*P.mp[0]+p[1]*P.mp[1]+p[2]*P.mp[2])/wsum, Tsd=Tlq-P.width;
  const L=(p[0]*P.lh[0]+p[1]*P.lh[1]+p[2]*P.lh[2])*1000;
  const betaSol=(p[0]*P.sh[0]+p[1]*P.sh[1]+p[2]*P.sh[2])/100;
  const betaOil=(1-wsum)*P.oilB/100*Math.max(Tsd-P.Troom,0)*0.5;
  return {Tlq,Tsd,L,beta:P.kb*(betaSol+betaOil)};
}
function solveStick(P,B,Ltot,E){
  const dx=P.dx||1e-3, R=P.dia/2*1e-3, NR=Math.max(4,Math.round(R/dx)), NZ=Math.max(6,Math.round(Ltot*1e-3/dx));
  const rho=P.rho,k=P.k,cps=P.cps,cpl=P.cpl,Tref=20,Tsd=B.Tsd,Tlq=B.Tlq,Lh=B.L,cpm=(cps+cpl)/2;
  const kpp=0.2;
  const sched=t=>{ // 서냉(실온) → 냉각(냉동기) → 실온
    if(t<P.tSlow*60) return {Ta:P.Troom,h:P.hRoom};
    if(t<(P.tSlow+P.tCold)*60) return {Ta:P.Tcold,h:P.hCold};
    return {Ta:P.Troom,h:P.hRoom};};
  let Uside,Ubot,Utop,Ta;
  const HofT=T=>T<=Tsd?rho*cps*(T-Tref):T>=Tlq?rho*(cps*(Tsd-Tref)+cpm*(Tlq-Tsd)+Lh+cpl*(T-Tlq)):rho*(cps*(Tsd-Tref)+cpm*(T-Tsd)+Lh*(T-Tsd)/(Tlq-Tsd));
  const H1=rho*cps*(Tsd-Tref), H2=H1+rho*(cpm*(Tlq-Tsd)+Lh);
  const TofH=H=>H<=H1?Tref+H/(rho*cps):H>=H2?Tlq+(H-H2)/(rho*cpl):Tsd+(H-H1)/(rho*(cpm+Lh/(Tlq-Tsd)));
  const aOf=T=>T<=Tsd?0:T>=Tlq?1:(T-Tsd)/(Tlq-Tsd);
  const n=NR*NZ, idx=(i,j,k)=>(k===0?i*NR+j:j*NR+i);
  const T=new Float64Array(n).fill(P.Tfill), H=new Float64Array(n), Tp=new Float64Array(n);
  for(let c=0;c<n;c++)H[c]=HofT(T[c]);
  const vol=new Float64Array(NR), Ar=new Float64Array(NR), Az=new Float64Array(NR);
  for(let i=0;i<NR;i++){vol[i]=PI*(2*i+1)*dx*dx*dx;Ar[i]=2*PI*(i+1)*dx*dx;Az[i]=PI*(2*i+1)*dx*dx;}
  const alpha=k/(rho*Math.min(cps,cpl)); const dt=Math.min(0.25*dx*dx/alpha,2);
  const ts=new Float64Array(n).fill(-1), Gm=new Float64Array(n), Lr=new Float64Array(n), Nn=new Float64Array(n);
  let t=0, tSkin=-1, Vliq=0, VliqPrev=0, maxDT=0, nSolid=0, lastT=0, lastC=0, Vc=0, filled=0, cavRow=0, rowFilled=0, hp=0;
  const cav=new Uint8Array(n), tc=new Float64Array(n).fill(-1), hpT=[], hpH=[];
  const passRoot={t1:-1,t2:-1}, passTip={t1:-1,t2:-1};
  const c0=idx(0,0), cTip=idx(0,NZ-1), cMidC=idx(0,NZ>>1), cMidS=idx(NR-1,NZ>>1);
  const tmax=7200;
  let fsEndCold=0;
  while(t<tmax && nSolid<n){
    const sc=sched(t); Ta=sc.Ta; Uside=1/(P.wall*1e-3/kpp+1/sc.h); Ubot=Uside; Utop=sc.h;
    Tp.set(T);
    for(let j=0;j<NZ;j++)for(let i=0;i<NR;i++){
      const c=idx(i,j), Tc=Tp[c]; let q=0;
      if(i>0) q+=k*Ar[i-1]*(Tp[c-1]-Tc)/dx;
      if(i<NR-1) q+=k*Ar[i]*(Tp[c+1]-Tc)/dx; else q+=Uside*Ar[i]*(Ta-Tc);
      if(j>0) q+=k*Az[i]*(Tp[c-NR]-Tc)/dx; else q+=Utop*Az[i]*(Ta-Tc);
      if(j<NZ-1) q+=k*Az[i]*(Tp[c+NR]-Tc)/dx; else q+=Ubot*Az[i]*(Ta-Tc);
      H[c]+=dt*q/vol[i]; T[c]=TofH(H[c]);
    }
    t+=dt;
    if(fsEndCold===0 && t>=(P.tSlow+P.tCold)*60){let sv=0,vt=0;for(let j=0;j<NZ;j++)for(let i=0;i<NR;i++){sv+=(1-aOf(T[idx(i,j)]))*vol[i];vt+=vol[i];}fsEndCold=sv/vt;}
    // 뿌리 표면 겔화 (중심 셀 액상분율 0.5) 이후, 액상 감소분 × β 만큼 수축공이 뿌리에서 아래로 자람
    let VliqNow=0; for(let j=0;j<NZ;j++)for(let i=0;i<NR;i++){const c=idx(i,j); if(!cav[c]) VliqNow+=aOf(T[c])*vol[i];}
    if(tSkin<0 && aOf(T[c0])<=0.5){tSkin=t; Vliq=VliqNow; VliqPrev=VliqNow;}
    if(tSkin>=0){
      Vc+=B.beta*Math.max(VliqPrev-VliqNow,0); VliqPrev=VliqNow;
      while(Vc-filled>1e-15 && cavRow<NZ){
        let cells=[],rowV=0;
        for(let i=0;i<NR;i++){const c=idx(cavRow,i,0); if(!cav[c]&&aOf(T[c])>0.5){cells.push(c);rowV+=vol[i];}}
        if(rowV<=0){ // 이 줄은 이미 굳음(표피): 아래에 액상이 남아 있으면 표피가 꺼지며 통과, 없으면 정지
          if(VliqNow<=1e-12)break;
          let below=false;for(let jj=cavRow+1;jj<NZ&&!below;jj++)for(let i=0;i<NR;i++){const c=idx(i,jj);if(!cav[c]&&aOf(T[c])>0.5){below=true;break;}}
          if(!below)break;
          cavRow++;rowFilled=0;hp=cavRow*dx*1000;continue;
        }
        const need=Vc-filled;
        if(need>=rowV-rowFilled){cells.forEach(c=>{cav[c]=1;tc[c]=t;});filled+=rowV-rowFilled;cavRow++;rowFilled=0;hp=cavRow*dx*1000;}
        else{rowFilled+=need;filled=Vc;hp=(cavRow+rowFilled/rowV)*dx*1000;}
      }
    }
    if(tSkin>=0&&(!hpH.length||hp!==hpH[hpH.length-1])){hpT.push(t);hpH.push(hp);}
    // 결정화 구간 통과 시간 (Tlq → Tlq−10)
    const pass=(pr,Tc)=>{if(pr.t1<0&&Tc<=Tlq)pr.t1=t; if(pr.t2<0&&Tc<=Tlq-10)pr.t2=t;};
    pass(passRoot,T[c0]); pass(passTip,T[cTip]);
    maxDT=Math.max(maxDT,T[cMidC]-T[cMidS]);
    // 응고 완료(고상분율 90%) 시점 기록 + G, L
    for(let j=0;j<NZ;j++)for(let i=0;i<NR;i++){const c=idx(i,j);
      if(ts[c]<0 && aOf(T[c])<=0.1){ts[c]=t;nSolid++;
        const Tl=i>0?Tp[c-1]:Tp[c], Tr=i<NR-1?Tp[c+1]:Tp[c]-(Tp[c]-Ta)*0.5, Tu=j>0?Tp[c-NR]:Tp[c], Td=j<NZ-1?Tp[c+NR]:Tp[c];
        const gr=(Tr-Tl)/(2*dx), gz=(Td-Tu)/(2*dx);
        const G=Math.hypot(gr,gz)/100; // ℃/cm
        const Lrate=Math.max((Tp[c]-T[c])/dt*60,1e-3); // ℃/min
        Gm[c]=G;Lr[c]=Lrate;Nn[c]=G/Math.sqrt(Lrate);
        if(t>lastT){lastT=t;lastC=c;}
      }}
  }
  // 수축공 부피수지
  const Vtot=vol.reduce((a,v)=>a+v*NZ,0);
  if(tSkin<0){tSkin=t;}
  let Nmin=1e9; for(let c=0;c<n;c++)if(ts[c]>=0&&Nn[c]<Nmin)Nmin=Nn[c];
  return {NR,NZ,dx,ts,Nn,cav,tc,hpT,hpH,hp,tSkin,lastT,lastI:lastC%NR,lastJ:(lastC/NR)|0,Nmin,maxDT,
    passRoot:passRoot.t2>0?passRoot.t2-passRoot.t1:NaN,passTip:passTip.t2>0?passTip.t2-passTip.t1:NaN,Vc,Vtot,tEnd:t,fsEndCold:fsEndCold||1};
}
function drawField(cv,S,vals,mode,L,E,hLim){
  const ctx=cv.getContext('2d'),W=cv.width,Hh=cv.height; ctx.clearRect(0,0,W,Hh);
  const pad=30, sc=Math.min((W-2*pad)/S.NR,(Hh-2*pad)/S.NZ), ox=Math.round((W-S.NR*sc)/2), oy=pad;
  const ink=cssVar('--ink'),muted=cssVar('--muted'),ok=cssVar('--ok'),bad=cssVar('--bad');
  let vmin=1e9,vmax=-1e9; for(let c=0;c<vals.length;c++){const v=vals[c];if(v<0||!isFinite(v))continue;vmin=Math.min(vmin,v);vmax=Math.max(vmax,v);}
  if(mode==='N'){vmin=0;vmax=Math.max(4,Math.min(vmax,12));}
  for(let j=0;j<S.NZ;j++)for(let i=0;i<S.NR;i++){const c=j*S.NR+i;let v=vals[c];
    let col;
    if(v<0||!isFinite(v))col='#888';
    else if(mode==='ts'){const u=(v-vmin)/Math.max(vmax-vmin,1e-9);col=`hsl(215,45%,${28+u*55}%)`;}
    else {const Nc=2; if(v<Nc){const u=Math.max(0,v/Nc);col=`hsl(5,70%,${40+u*25}%)`;} else {const u=Math.min(1,(v-Nc)/(vmax-Nc+1e-9));col=`hsl(150,35%,${45+u*40}%)`;}}
    ctx.fillStyle=col; ctx.fillRect(ox+i*sc,oy+j*sc,sc+0.5,sc+0.5);
    if(mode==='ts'&&S.cav[c]){ctx.fillStyle=ink;ctx.fillRect(ox+i*sc,oy+j*sc,sc+0.5,sc+0.5);}
  }
  ctx.strokeStyle=muted;ctx.lineWidth=1;ctx.strokeRect(ox,oy,S.NR*sc,S.NZ*sc);
  // 매입부 경계(뿌리에서 E), 허용선
  const yE=oy+E*sc, yLim=oy+(hLim)*sc;
  ctx.setLineDash([3,2]);ctx.strokeStyle=ink;ctx.beginPath();ctx.moveTo(ox,yE);ctx.lineTo(ox+S.NR*sc,yE);ctx.stroke();ctx.setLineDash([]);
  ctx.strokeStyle=ok;ctx.lineWidth=1.5;ctx.beginPath();ctx.moveTo(ox-6,yLim);ctx.lineTo(ox+S.NR*sc+6,yLim);ctx.stroke();
  ctx.font='600 10.5px Noto Sans KR, Malgun Gothic, sans-serif';ctx.fillStyle=ink;ctx.textAlign='center';
  ctx.fillText('바닥 (충전면)',ox+S.NR*sc/2,oy-9);ctx.fillText('사용부 끝',ox+S.NR*sc/2,oy+S.NZ*sc+16);
  ctx.save();ctx.translate(ox-14,oy+S.NZ*sc/2);ctx.rotate(-PI/2);ctx.fillStyle=muted;ctx.fillText('중심축',0,0);ctx.restore();
  ctx.save();ctx.translate(ox+S.NR*sc+16,oy+S.NZ*sc/2);ctx.rotate(PI/2);ctx.fillStyle=muted;ctx.fillText('PP 벽',0,0);ctx.restore();
  ctx.fillStyle=muted;ctx.textAlign='left';ctx.font='10px Noto Sans KR, Malgun Gothic, sans-serif';
  ctx.textAlign='right';ctx.fillText('매입부 '+E+' mm',ox-4,yE+4);ctx.textAlign='left';ctx.fillStyle=ok;ctx.fillText('허용',ox+S.NR*sc+8,yLim+4);
}

let physCache={};
function physRun(p,c,dx){const key=JSON.stringify([p,c,state.L,state.E,$('pKb').value,mps(),dx||0]);if(physCache[key])return physCache[key];const P=physParams(c);if(dx)P.dx=dx;const S=solveStick(P,bulkProps(P,p),state.L,state.E);physCache[key]=S;return S;}
// 격자 독립성: 현재 처방, LT·DOE 조건을 2.0/1.0/0.5 mm 격자로 계산
$('gridChk').onclick=()=>{
  const p=state.w.map(v=>v/100), out=[];
  $('gridOut').textContent='계산 중…';
  setTimeout(()=>{
    for(const [nm,c] of [['LT',cond('c')],['DOE',cond('r')]]){
      const row=[2e-3,1e-3,0.5e-3].map(dx=>{const S=physRun(p,c,dx);return `${(dx*1000).toFixed(1)} mm: 핀홀 ${S.hp.toFixed(1)} mm, 응고 ${(S.lastT/60).toFixed(1)} 분, ΔT ${S.maxDT.toFixed(1)} ℃`;});
      out.push(`<b>${nm}</b> → `+row.join(' / '));
    }
    const h=[2e-3,1e-3,0.5e-3].map(dx=>physRun(p,cond('c'),dx).hp); const dev=Math.abs(h[1]-h[2])/Math.max(h[2],0.1)*100;
    out.push(`1.0 mm와 0.5 mm의 핀홀 높이 차이 ${dev.toFixed(1)}% (LT 조건). 5% 미만이면 1 mm 격자로 충분합니다.`);
    $('gridOut').innerHTML=out.join('<br>');
  },20);
};
// Niyama 격자 CSV: 절단면 2 mm 격자 매칭용 (LT 조건). z=바닥에서 거리, r=중심축에서 거리
$('nyExport').onclick=()=>{
  const p=state.w.map(v=>v/100), S=physRun(p,cond('c'));
  const idx=(i,j)=>j*S.NR+i; let csv="z_mm,r_mm,solidified_min,niyama,cavity\n";
  for(let j=0;j<S.NZ;j++)for(let i=0;i<S.NR;i++){const c=idx(i,j);csv+=`${((j+0.5)*S.dx*1000).toFixed(1)},${((i+0.5)*S.dx*1000).toFixed(1)},${S.ts[c]>=0?(S.ts[c]/60).toFixed(2):''},${isFinite(S.Nn[c])&&S.ts[c]>=0?S.Nn[c].toFixed(3):''},${S.cav[c]?1:0}\n`;}
  const blob=new Blob(["\ufeff"+csv],{type:'text/csv'});const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download=`niyama_grid_A${state.w[0]}_B${state.w[1]}_C${state.w[2]}.csv`;a.click();
};
// 물성 메모: 벌크 잠열과 Chakraborty 식(5) 실패 조건
function paintPhysNote(){
  const p=state.w.map(v=>v/100), P=physParams(cond('c')), B=bulkProps(P,p);
  const Lb=B.L/1000, rhs=(B.Tlq+273.15)*(P.cpl-P.cps)/1000, split=Lb<rhs;
  $('physNote').innerHTML=`물성 메모: 왁스 기준 잠열 ${P.lh[0]} kJ/kg × 왁스 분율 ${(p[0]+p[1]+p[2]).toFixed(2)} = 벌크 잠열 ${Lb.toFixed(1)} kJ/kg, 액상선 ${B.Tlq.toFixed(1)} ℃, 고상선 ${B.Tsd.toFixed(1)} ℃, 수축률 β ${(B.beta*100).toFixed(1)}% (kβ ${P.kb}). `+
  `Chakraborty(2017) 식(5) 실패 조건 h<sub>sl</sub> &lt; T<sub>m</sub>(c<sub>pl</sub> − c<sub>ps</sub>): ${Lb.toFixed(1)} ${split?'&lt;':'≥'} ${(B.Tlq+273.15).toFixed(0)} K × ${P.cpl-P.cps} J/kg·K = ${rhs.toFixed(1)} kJ/kg → ${split?'조건 성립, 비열 흡수형 식은 발산하므로 현열·잠열 분리형이 필요':'조건 불성립, 두 식 모두 사용 가능'}. 열전달계수 실온 ${P.hRoom} / 냉동기 ${P.hCold} W/m²·K는 자연·강제대류 교과서 범위의 가정값이며 열전대 실측으로 보정 예정.`;
}

/* ===== 3차 모델 추가 실험 계획: 변 1/3 지점 6점 ({3,3} 격자의 변 위 점) ===== */
const AUG=[[10,6,2],[6,10,2],[10,2,6],[6,2,10],[2,10,6],[2,6,10]];
const sameP=(r,q)=>r.p.every((v,i)=>Math.abs(v*100-q[i])<0.051);
function paintAug(){
  const M=meas(), p=MODELS.fc.df, rk=rankOf(designOf('fc',M)), n=M.length;
  const plan=RUNS.filter(r=>!isMeas(r)), rkPlan=rankOf(designOf('fc',RUNS));
  const frac=q=>q.map(v=>{const x=(v-2)/12;return Math.abs(x-2/3)<1e-6?"2/3":Math.abs(x-1/3)<1e-6?"1/3":"0";}).join(", ");
  let rows=AUG.map((q,i)=>{const done=M.find(r=>sameP(r,q)), pl=plan.find(r=>sameP(r,q)), pr=predict(F,q.map(v=>v/100));
    const st=done?`<span class="st ok">측정 완료</span>`:pl?`<span class="st warn">미측정</span>`:`<span class="st na">없음</span>`;
    return `<tr><td class="c">${i+1}</td><td class="c">${done?done.k:pl?pl.k:'–'}</td><td class="c">${q[0]} / ${q[1]} / ${q[2]}</td><td class="num">${done?(+done.h).toFixed(1)+' mm':'–'}</td><td class="num">${pr.h.toFixed(1)} mm</td><td class="c">${done?done.crack+' / '+(done.n||6):'–'}</td><td class="c">${done?done.dent+' / '+(done.n||6):'–'}</td><td class="c">${st}</td></tr>`;}).join('');
  $('augTbl').innerHTML=`<tr><th>번호</th><th>런</th><th>조성 A / B / C %</th><th>실측 핀홀 평균</th><th>모델 계산값</th><th>크랙 (개수 / 시료)</th><th>함몰 (개수 / 시료)</th><th>상태</th></tr>`+rows;
  const nDone=AUG.filter(q=>M.find(r=>sameP(r,q))).length;
  let t;
  if(rk===p){t=`3차(Full cubic) 모델 추정 가능: 설계행렬 랭크 ${rk} / ${p}, 측정 ${n}런, 잔차 자유도 ${n-p}. 변 1/3 지점 6점 중 ${nDone}점 측정 완료.`+(nDone<6?` 6점을 모두 채우면 삼각도 전 영역의 예측 분산이 고르게 낮아집니다.`:'');}
  else{t=`3차(Full cubic) 모델은 항이 ${p}개인데 현재 측정 조성으로는 설계행렬 랭크가 ${rk} / ${p}라 추정할 수 없습니다. 꼭짓점·변 중점·중심·축점은 모두 삼각도의 대칭축 위에 있어서 AB(A−B)·AC(A−C)·BC(B−C) 세 항을 서로 구분하지 못합니다. 같은 조성을 반복 충진해도 랭크는 그대로이고, 대칭축 밖의 조성이 필요합니다. 최소 ${p-rk}개 조성이면 계산은 되지만 잔차 자유도와 예측 분산을 고려하면 아래 변 1/3 지점 6점을 권장합니다(6점 추가 시 ${n+6-nDone}런, 잔차 자유도 ${n+6-nDone-p}).`
    +(plan.length?` 지금 미측정으로 올려 둔 ${plan.length}줄까지 측정하면 랭크 ${rkPlan} / ${p}${rkPlan===p?'로 추정 가능해집니다.':'입니다.'}`:'');}
  $('augNote').textContent=t;
  $('augAdd').disabled=AUG.every(q=>RUNS.find(r=>sameP(r,q)));
}
$('augAdd').onclick=()=>{AUG.forEach(q=>{if(!RUNS.find(r=>sameP(r,q)))RUNS.push({k:nextKey(),p:q.map(v=>v/100),h:null,n:6,crack:0,dent:0,memo:"3차 모델 추가점"});});saveRuns();refit();};

/* ===== 현상 사진: 결함 종류(crack·dent·pin)별 대표 사진. PHEN0은 파일에 내장, 직접 등록한 사진은 브라우저에 저장 ===== */
const PHEN0={crack:[{src:"assets/phenomena/crack.jpg",cap:"크랙"}],dent:[{src:"assets/phenomena/dent.jpg",cap:"함몰"},{src:"assets/phenomena/dent_side.jpg",cap:"옆면 수축 함몰"}],pin:[{src:"assets/phenomena/pinhole.jpg",cap:"핀홀"},{src:"assets/phenomena/pinhole_break.jpg",cap:"핀홀로 인한 부러짐"}],tear:[{src:"assets/phenomena/tear.jpg",cap:"내캡에 묻어난 뜯김",fit:1}]};
let PHEN=Object.assign({},PHEN0);
try{Object.assign(PHEN,JSON.parse(localStorage.getItem('ltpred_phen')||'{}'));}catch(e){}
function loadPhen(file,key){const rd=new FileReader();rd.onload=()=>{const im=new Image();im.onload=()=>{
  const s=Math.min(1,720/Math.max(im.width,im.height)),cv=document.createElement('canvas');cv.width=Math.round(im.width*s);cv.height=Math.round(im.height*s);
  cv.getContext('2d').drawImage(im,0,0,cv.width,cv.height);const cap=(prompt('사진 설명(예: 옆면 수축 함몰). 비워 두면 항목 이름으로 표시합니다.')||'').trim()||{crack:'크랙',dent:'함몰',pin:'핀홀'}[key];PHEN[key]=(PHEN[key]||[]).concat([{src:cv.toDataURL('image/jpeg',0.82),cap}]);
  const own={};for(const k in PHEN)if(PHEN[k]!==PHEN0[k])own[k]=PHEN[k];
  try{localStorage.setItem('ltpred_phen',JSON.stringify(own));}catch(e){alert('브라우저 저장 공간이 부족해 사진을 저장하지 못했습니다.');}
  calc(true);};im.src=rd.result;};rd.readAsDataURL(file);}
// 현재 처방과 가장 가까운 실험점의 실측값을 한 줄로 (거리 = 세 왁스 함량 차이 중 최댓값, %p)
function paintPhoto(){
  const p=state.w.map(v=>v/100), map={};meas().forEach(r=>{const k=r.p.map(v=>(v*100).toFixed(1)).join('/');(map[k]=map[k]||[]).push(r);});
  const list=Object.values(map).map(rs=>({p:rs[0].p,d:Math.max(...rs[0].p.map((v,i)=>Math.abs(v-p[i])))*100,h:rs.reduce((s,r)=>s+ +r.h,0)/rs.length,crack:rs.reduce((s,r)=>s+r.crack,0),dent:rs.reduce((s,r)=>s+r.dent,0),n:rs.reduce((s,r)=>s+(r.n||6),0),names:rs.map(r=>r.k).join('·')})).sort((a,b)=>a.d-b.d);
  if(!list.length){$('phCap').textContent='';return;}
  const c=list[0];
  $('phCap').innerHTML=`참고: 가장 가까운 실험점 <b>${c.names}</b> (A ${(c.p[0]*100).toFixed(0)} / B ${(c.p[1]*100).toFixed(0)} / C ${(c.p[2]*100).toFixed(0)} %, ${c.d<0.06?'같은 조성':'조성 차이 최대 '+c.d.toFixed(1)+'%p'})의 실측은 핀홀 ${c.h.toFixed(1)} mm, 크랙 ${c.crack}/${c.n}, 함몰 ${c.dent}/${c.n}. 사진을 누르면 크게 보입니다.`;
}

/* ===== 충진·응고 시뮬레이션: 냉각 해석의 응고 시각을 따라 재생, 최종 핀홀 높이는 예측식 값에 맞춤 ===== */
const SIM={S:null,t:0,fill:0,phase:0,running:false,speed:120,key:'',sc:10,three:null,texCv:document.createElement('canvas')};
function simSync(){ // 처방·조건·모델이 바뀌었을 때만 다시 준비
  const p=state.w.map(v=>v/100), which='c', c=cond(which);
  const key=JSON.stringify([p,c,cond('r'),state.L,state.E,$('pKb').value,mps(),F.key,F.bh,jmode(),jn()]);
  if(key===SIM.key)return; SIM.key=key;
  const S=physRun(p,c), S0=physRun(p,cond('r')), pr=predict(F,p);
  const ratio=(which==='c'&&S0.hp>0.5)?Math.max(0.5,Math.min(2,S.hp/S0.hp)):1;
  SIM.S=S;SIM.c=c;SIM.which=which;SIM.pr=pr;SIM.hFinal=cl(pr.h*ratio,0,state.L);
  SIM.J=judge({h:SIM.hFinal,sh:pr.sh!=null?pr.sh*ratio:null,crack:pr.crack,dent:pr.dent},state.L,state.E);
  SIM.r0=cl(Math.sqrt(3*S.Vc/(PI*Math.max(S.hp,1)*1e-3))*1e3,1.2,3.2); // 수축 부피와 높이에서 구한 입구 반지름 mm
  SIM.tEnd=Math.max(S.lastT,S.hpT.length?S.hpT[S.hpT.length-1]:0);
  let vt=0;const vv=[];for(let j=0;j<S.NZ;j++)for(let i=0;i<S.NR;i++){const v=2*i+1;vv.push(v);vt+=v;}SIM.vv=vv;SIM.vt=vt;
  SIM.texCv.width=2*S.NR*SIM.sc;SIM.texCv.height=S.NZ*SIM.sc;
  $('simTitle').textContent=`A ${state.w[0]} / B ${state.w[1]} / C ${state.w[2]} %`;
  $('simLim').textContent=SIM.J.hLim.toFixed(1)+' mm';
  if(SIM.three)simBuild();
  simReset();
}
function simReset(){SIM.t=SIM.tEnd||0;SIM.fill=1;SIM.phase=2;SIM.running=false;$('simStart').textContent='▶ 충전부터 재생';simPaint();} // 기본 화면은 최종 예상 단면
function simG(){const S=SIM.S,T=S.hpT;if(!T.length||S.hp<=0)return 0;let k=-1;for(let i=0;i<T.length&&T[i]<=SIM.t;i++)k=i;return k<0?0:cl(S.hpH[k]/S.hp);}
function simFs(){const S=SIM.S;let s=0;for(let c=0;c<S.ts.length;c++)if(S.ts[c]>=0&&S.ts[c]<=SIM.t)s+=SIM.vv[c];return s/SIM.vt;}
function simPhaseOf(){if(SIM.phase<=1)return SIM.phase;return SIM.t>=SIM.tEnd?3:2;}
function simDrawTex(){
  const S=SIM.S,cv=SIM.texCv,ctx=cv.getContext('2d'),sc=SIM.sc,NR=S.NR,NZ=S.NZ,W=cv.width,H=cv.height,tau=SIM.t;
  ctx.clearRect(0,0,W,H);
  const j0=Math.round(NZ*(1-SIM.fill)), w=90;
  for(let j=j0;j<NZ;j++)for(let i=0;i<NR;i++){const ts=S.ts[j*NR+i];
    const u=SIM.phase>=2&&ts>=0?cl((tau-(ts-w))/w):0;
    ctx.fillStyle=`rgb(${Math.round(255-17*u)},${Math.round(176+52*u)},${Math.round(46+159*u)})`;
    ctx.fillRect((NR+i)*sc,j*sc,sc+0.6,sc+0.6);ctx.fillRect((NR-1-i)*sc,j*sc,sc+0.6,sc+0.6);}
  const g=simG(), D=SIM.hFinal*g, r=SIM.r0*Math.sqrt(g), cx=W/2;
  if(D>0.15){ctx.fillStyle='#05070d';ctx.beginPath();ctx.moveTo(cx-r*sc,0);
    for(let k=1;k<=24;k++){const z=D*k/24;ctx.lineTo(cx-r*Math.pow(1-k/24,0.55)*sc,z*sc);}
    for(let k=24;k>=0;k--){const z=D*k/24;ctx.lineTo(cx+r*Math.pow(1-k/24,0.55)*sc,z*sc);}
    ctx.closePath();ctx.fill();}
  if(SIM.fill>=1){ // 매입부 경계(점선)
    ctx.strokeStyle='rgba(15,19,32,.75)';ctx.lineWidth=1.5;ctx.setLineDash([6,4]);ctx.beginPath();ctx.moveTo(0,state.E*sc);ctx.lineTo(W,state.E*sc);ctx.stroke();ctx.setLineDash([]);}
  { // 허용선: 충전 단계부터 항상 표시
    const yl=SIM.J.hLim*sc;ctx.strokeStyle='#10b981';ctx.lineWidth=5;ctx.beginPath();ctx.moveTo(0,yl);ctx.lineTo(W,yl);ctx.stroke();
    const lab='허용선 '+SIM.J.hLim.toFixed(1)+' mm';ctx.font='bold 20px sans-serif';ctx.textBaseline='top';const tw=ctx.measureText(lab).width;
    ctx.fillStyle='rgba(6,95,70,.92)';ctx.fillRect(4,yl+5,tw+12,27);ctx.fillStyle='#fff';ctx.fillText(lab,10,yl+8);}
  if(SIM.phase===3){ // 크랙·함몰 예상 위치 예시
    const rcC=riskClass(SIM.pr.crack), rcD=riskClass(SIM.pr.dent);
    if(rcC!=='ok'){const y=Math.min(H-3*sc,Math.max(SIM.hFinal,state.E)*sc+2.5*sc);ctx.strokeStyle='#b45309';ctx.lineWidth=rcC==='bad'?3:2;if(rcC==='warn')ctx.setLineDash([5,4]);
      ctx.beginPath();const zz=[0,.12,.27,.4,.55,.7,.84,1],dy=[0,6,-4,7,-5,5,-6,0];zz.forEach((f,k)=>{const x=f*W,yy=y+dy[k]*(sc/10);k?ctx.lineTo(x,yy):ctx.moveTo(x,yy);});ctx.stroke();ctx.setLineDash([]);}
    if(rcD!=='ok'){const y=Math.max(SIM.hFinal*0.55,2)*sc,rx=(rcD==='bad'?2.2:1.4)*sc,ry=(rcD==='bad'?5:3.5)*sc;ctx.fillStyle='#b45309';
      [0,W].forEach(x=>{ctx.beginPath();ctx.ellipse(x,y,rx,ry,0,0,PI*2);ctx.fill();});}
  }
}
function simPaint(){
  if(!SIM.S)return; SIM.phase=simPhaseOf(); simDrawTex();
  const g=simG(), fs=SIM.phase>=2?simFs():0, ph=SIM.phase, c=SIM.c;
  document.querySelectorAll('#simPhase .sstep').forEach(el=>{const s=+el.dataset.s;el.classList.toggle('active',s===ph);el.classList.toggle('done',s<ph);});
  $('simFs').textContent=(ph===3?100:fs*100).toFixed(0)+' %';$('simH').textContent=(SIM.hFinal*g).toFixed(1)+' mm';
  $('simSub').textContent=['','[1/3] 충전','[2/3] 냉각, 굳는 중','[3/3] 판정 (예상 단면)'][ph];
  const st=$('simStamp');st.className='sstamp';
  if(ph===3){const J=SIM.J;st.classList.add(J.pinOK?'ok':'bad');st.innerHTML=(J.pinOK?'핀홀 적합':'핀홀 부적합')+`<small>핀홀 ${SIM.hFinal.toFixed(1)} mm, 허용 ${J.hLim.toFixed(1)} mm<br>크랙 ${(SIM.pr.crack*100).toFixed(0)}%, 함몰 ${(SIM.pr.dent*100).toFixed(0)}%</small>`;}
  else st.textContent='진행 중';
  if(SIM.three){try{simUpdate3D(g,fs);}catch(e){SIM.three=null;simFlat('3D 표시 중 오류가 나서 2D 단면으로 표시합니다.');}}
}
function simBuild(){ // 반 자른 스틱: 뒤쪽 반원통(왁스) + 절단면(단면 그림) + 반투명 용기
  const {THREE}=window.T3, T=SIM.three, S=SIM.S, R=S.NR*S.dx*1000, L=S.NZ*S.dx*1000, E=state.E;
  while(T.grp.children.length){const o=T.grp.children.pop();o.geometry&&o.geometry.dispose();o.material&&o.material.dispose();}
  if(T.tex)T.tex.dispose(); T.tex=new THREE.CanvasTexture(SIM.texCv);T.tex.colorSpace=THREE.SRGBColorSpace;T.tex.magFilter=THREE.NearestFilter;
  T.wax=new THREE.Mesh(new THREE.CylinderGeometry(R,R,L,48,1,false,PI/2,PI),new THREE.MeshStandardMaterial({color:0xffb02e,roughness:.55,metalness:.05}));
  T.face=new THREE.Mesh(new THREE.PlaneGeometry(2*R,L),new THREE.MeshBasicMaterial({map:T.tex,transparent:true}));T.face.position.z=0.03;
  T.hole=new THREE.Mesh(new THREE.CircleGeometry(1,24,0,PI),new THREE.MeshBasicMaterial({color:0x05070d}));T.hole.rotation.x=-PI/2;T.hole.position.y=L/2+0.06;
  const shell=new THREE.Mesh(new THREE.CylinderGeometry(R+1,R+1,L+1.5,48,1,true,PI/2,PI),new THREE.MeshStandardMaterial({color:0x9fb4d8,transparent:true,opacity:.2,side:THREE.DoubleSide,roughness:.3,depthWrite:false}));shell.position.y=-0.75;
  const cup=new THREE.Mesh(new THREE.CylinderGeometry(R+2.2,R+2.2,E,48,1,true,PI/2,PI),new THREE.MeshStandardMaterial({color:0x8090aa,transparent:true,opacity:.45,side:THREE.DoubleSide,metalness:.3,roughness:.4,depthWrite:false}));cup.position.y=L/2-E/2;
  T.nozzle=new THREE.Mesh(new THREE.CylinderGeometry(2.4,1.8,8,16),new THREE.MeshStandardMaterial({color:0xb0b8c8,metalness:.9,roughness:.3}));T.nozzle.position.y=L/2+9;
  T.stream=new THREE.Mesh(new THREE.CylinderGeometry(1.1,1.1,1,12),new THREE.MeshBasicMaterial({color:0xffb02e}));
  T.grp.add(T.wax,T.face,T.hole,shell,cup,T.nozzle,T.stream);T.L=L;T.R=R;
  T.cam.position.set(L*1.3,L*0.7,L*4.0);T.ctl.target.set(0,5,0);T.ctl.update();
}
function simUpdate3D(g,fs){
  const T=SIM.three,L=T.L,f=Math.max(SIM.fill,0.001); T.tex.needsUpdate=true;
  T.wax.scale.y=f;T.wax.position.y=-L/2+f*L/2;T.wax.visible=SIM.fill>0;
  const u=SIM.phase===3?1:fs;T.wax.material.color.setRGB((255-17*u)/255,(176+52*u)/255,(46+159*u)/255,window.T3.THREE.SRGBColorSpace);
  const r=SIM.r0*Math.sqrt(g);T.hole.visible=g>0.01;T.hole.scale.set(r,r,1);
  const filling=SIM.phase===1;T.nozzle.visible=SIM.phase<=1;T.stream.visible=filling;
  if(filling){const top=L/2+5,bot=-L/2+SIM.fill*L;T.stream.scale.y=Math.max(top-bot,0.1);T.stream.position.y=(top+bot)/2;}
}
function simInit3D(){
  if(SIM.three||!window.T3)return; const {THREE,OrbitControls}=window.T3, cv=$('sim3d');
  try{
    const ren=new THREE.WebGLRenderer({canvas:cv,antialias:true,alpha:true});ren.setPixelRatio(Math.min(window.devicePixelRatio,2));
    const scene=new THREE.Scene(), cam=new THREE.PerspectiveCamera(32,1,0.1,2000), ctl=new OrbitControls(cam,cv);ctl.enableDamping=true;ctl.dampingFactor=.08;ctl.enablePan=false;
    scene.add(new THREE.AmbientLight(0xffffff,.75));const k=new THREE.DirectionalLight(0xffffff,1.1);k.position.set(40,80,90);scene.add(k);const rim=new THREE.DirectionalLight(0xa0c0ff,.5);rim.position.set(-60,30,-40);scene.add(rim);
    const grp=new THREE.Group();scene.add(grp);
    SIM.three={ren,scene,cam,ctl,grp};
    const fit=()=>{const w=cv.clientWidth||600,h=cv.clientHeight||430;ren.setSize(w,h,false);cam.aspect=w/h;cam.updateProjectionMatrix();};
    fit();window.addEventListener('resize',fit);SIM.fit=fit;
    $('simMsg').textContent='';const flat=$('simView').querySelector('canvas.flat');if(flat)flat.remove();cv.style.display='';
    if(SIM.S){simBuild();simPaint();}
  }catch(e){SIM.three=null;simFlat('3D 표시를 지원하지 않는 환경이라 2D 단면으로 표시합니다.');}
}
function simFlat(msg){ // 3D를 못 쓰면 단면 그림만 2D로 재생
  if(SIM.three)return;$('sim3d').style.display='none';SIM.texCv.className='flat';if(!SIM.texCv.parentNode)$('simView').appendChild(SIM.texCv);$('simMsg').textContent=msg;}
window.addEventListener('three-ready',simInit3D);
setTimeout(()=>{if(!SIM.three)simFlat('인터넷 연결 시 3D로 표시됩니다.');},6000);
$('simStart').onclick=()=>{if(!SIM.S)return;if(SIM.phase===3||SIM.phase===0){SIM.t=0;SIM.fill=0;SIM.phase=1;SIM.running=true;}else SIM.running=!SIM.running;$('simStart').textContent=SIM.running?'⏸ 일시정지':'▶ 재개';};
let simLast=performance.now();
setTimeout(()=>{if(SIM.S&&!SIM.running&&!SIM.auto){SIM.auto=true;$('simStart').click();}},7000);
function simLoop(now){const dt=Math.min(0.05,(now-simLast)/1000);simLast=now;
  if(SIM.S&&SIM.running){
    if(SIM.phase===1){SIM.fill=Math.min(1,SIM.fill+dt/5);if(SIM.fill>=1)SIM.phase=2;}
    else{SIM.t+=dt*SIM.speed;if(SIM.t>=SIM.tEnd){SIM.t=SIM.tEnd;SIM.running=false;$('simStart').textContent='▶ 충전부터 재생';}}
    simPaint();
  }
  if(SIM.three){try{SIM.three.ctl.update();SIM.three.ren.render(SIM.three.scene,SIM.three.cam);}catch(e){SIM.three=null;simFlat('3D 표시 중 오류가 나서 2D 단면으로 표시합니다.');}}
  requestAnimationFrame(simLoop);}
requestAnimationFrame(simLoop);

$('lb').onclick=()=>{$('lb').hidden=true;};
/* ===== 시험 항목 정의 ===== */
const ITEMS=[
  {g:"불량",n:"크 랙",k:"충전 품 내용물 외관 확인, 크랙 여부 확인",key:"crack"},
  {g:"불량",n:"함 몰",k:"충전 품 내용물 외관 확인, 핀홀 현상으로 내용물 함몰 발생 유무 확인",key:"dent"},
  {g:"불량",n:"핀 홀",k:"충전 품 내용물 외관 확인, 핀홀 확인 (사용부의 1/3 이하 허용)",key:"pin"},
  {g:"불량",n:"얼굴면 뜯김",k:"충전 품 얼굴면 외관 확인, 뜯김 여부 확인",key:"tear"},
];

/* ===== 실험점 버튼 / 입력 ===== */
function paintRunBtns(){const el=$("runBtns");el.innerHTML="";RUNS.forEach(r=>{const b=document.createElement("button");b.textContent=r.k;b.title=r.p.map(v=>(v*100).toFixed(0)).join(" / ");b.onclick=()=>{state.w=r.p.map(v=>+(v*100).toFixed(2));syncInputs();calc();};el.appendChild(b);});}
paintRunBtns();
function syncInputs(){["w1","w2","w3"].forEach((id,i)=>$(id).value=state.w[i]);}
function readInputs(){state.w=["w1","w2","w3"].map(id=>+$(id).value||0);state.L=+$("len").value||30;state.E=+$("emb").value||0;}
["w1","w2","w3","mp1","mp2","mp3","len","emb","cMelt","cFill","cSlow","cColdT","cCold","cRoom","rMelt","rFill","rSlow","rColdT","rCold","rRoom","pKb"].forEach(id=>$(id).addEventListener("change",()=>{readInputs();calc();}));
["w1","w2","w3"].forEach(id=>$(id).addEventListener("input",()=>{readInputs();calc(true);}));
$("btnPrint").onclick=()=>{$("memoPrint").textContent=$("memo").value;window.print();};
["fCust","fProd","fBulk","fDate","fWho","fCap","cSpeed","cMelt"].forEach(id=>$(id).addEventListener("input",()=>calc(true)));
$("memo").addEventListener("input",()=>$("memoPrint").textContent="");
$("fDate").value=new Date().toISOString().slice(0,10).replace(/-/g,".");

/* ===== 계산 ===== */
function calc(light){
  const sum=state.w.reduce((a,b)=>a+b,0), off=Math.abs(sum-18)>0.05, low=state.w.some(v=>v<2-1e-9);
  $("wSum").innerHTML=`${sum.toFixed(1)} %`+((off||low)?` <span class="st bad">${off?'18%로 맞춰주세요':'각 2% 이상'}</span>`:'');
  const p=state.w.map(v=>v/100), L=state.L, E=state.E;
  const MP=mps(); const Tm=(p[0]*MP[0]+p[1]*MP[1]+p[2]*MP[2])/(p[0]+p[1]+p[2]); $("wTm").textContent=Tm.toFixed(1)+" ℃";
  document.querySelectorAll("#runBtns button").forEach(b=>{const r=RUNS.find(x=>x.k===b.textContent);if(r)b.setAttribute("aria-pressed",r.p.every((v,i)=>Math.abs(v*100-state.w[i])<0.051));});
  const pr=predict(F,p);
  // 냉각 조건 보정: LT 조건 / DOE 기준 조건 응고 해석 비율
  let S1=null,S0=null,ratio=1;
  if(!light){
    const c1=cond('c'), c0=cond('r');
    S1=physRun(p,c1); S0=physRun(p,c0);
    if(S0.hp>0.5) ratio=Math.max(0.5,Math.min(2,S1.hp/S0.hp));
  }
  const prAdj={h:pr.h*ratio,sh:pr.sh!=null?pr.sh*ratio:null,crack:pr.crack,dent:pr.dent};
  const J=judge(prAdj,L,E);
  // 시험 결과 표
  const rc=riskClass;
  const txt={ok:"이상 없음",warn:"주의",bad:"발생 예상"};
  const cards=ITEMS.map(it=>{
    let cls,chip,body; const name=it.key==='tear'?it.n:it.n.replace(' ','');
    if(it.key==="pin"){cls=J.pinCls;chip=J.pinOK?'적합':'부적합';body=`${prAdj.h.toFixed(1)} mm (허용 ${J.hLim.toFixed(1)} mm)`;}
    else{const v=pr[it.key];if(v==null){cls='na';chip='기록 없음';body='발생률 –';}else{cls=rc(v);chip=txt[cls];body=`발생률 ${(v*100).toFixed(0)}%`;}}
    const list=PHEN[it.key]||[];
    const ph=`<div class="phstack n${Math.min(list.length,2)}">`+list.slice(0,2).map(x=>`<figure data-cap="${x.cap}"><img src="${x.src}" alt="${x.cap} 현상 사진"${x.fit?' class="fit"':''}><figcaption>${x.cap}</figcaption></figure>`).join('')+`</div>`;
    return `<div class="rcard ${cls}" title="기준: ${it.k}">${ph}<h5><span>${name}</span><span class="st ${cls}">${chip}</span></h5><p>${body}</p></div>`;
  }).join('');
  $("resCards").innerHTML=cards;
  $("resCards").querySelectorAll('figure').forEach(f=>f.onclick=()=>{const lb=$('lb');lb.querySelector('img').src=f.querySelector('img').src;lb.querySelector('div').textContent=f.dataset.cap+' (화면을 누르면 닫힙니다)';lb.hidden=false;});
  paintPhoto();
  // 종합 의견
  const op=[];
  const third=J.ratio<=1/3?"하부 1/3 이내":J.ratio<=2/3?"하부 2/3 구간":"사용부 대부분";
  op.push(`<p><b>1. 핀홀</b> → 충전 및 냉각 과정 중 수축으로 바닥에서 약 ${prAdj.h.toFixed(1)} mm(사용부 ${third}, ${(J.ratio*100).toFixed(0)}%) 높이까지 핀홀 발생 예상(배치 간 편차 약 ±3 mm). ${J.pinOK?'허용 기준(사용부 1/3) 이내.':'허용 기준(사용부 1/3) 초과, 처방 또는 충전 조건 조정 필요.'}</p>`);
  const rcC=riskClass(pr.crack), rcD=riskClass(pr.dent);
  if(rcC!=="ok") op.push(`<p><b>2. 크랙</b> → 왁스 C(저융점) 비율 영향으로 크랙 ${riskText(pr.crack)} 예상.${rcC==="bad"?' 고융점 왁스(A·B) 비율 상향 검토.':''}</p>`);
  else op.push(`<p><b>2. 크랙</b> → 이상 없음 예상 (${riskText(pr.crack)}).</p>`);
  if(rcD!=="ok") op.push(`<p><b>3. 함몰</b> → 핀홀 현상에 따른 얼굴면·옆면 함몰 ${riskText(pr.dent)} 예상.</p>`);
  else op.push(`<p><b>3. 함몰</b> → 이상 없음 예상 (${riskText(pr.dent)}).</p>`);
  if(S1){
    const c1=cond('c');
    if(Math.abs(ratio-1)>0.05) op.push(`<p><b>4. 냉각 조건</b> → 입력한 조건(충전 ${c1.Tfill}℃, 냉각 ${c1.Tcold}℃ ${c1.tCold}분)이 실험을 수행한 조건과 달라 핀홀 예측값을 ${ratio>1?'상향':'하향'}(×${ratio.toFixed(2)}) 보정함. 이 보정은 응고 해석의 비율로 계산한 참고값이며 실측으로 검증되지 않았음.</p>`);
    if(S1.fsEndCold<0.9) op.push(`<p><b>5. 냉각 시간</b> → 냉각 종료 시 고상분율 ${(S1.fsEndCold*100).toFixed(0)}%로 완전 응고 전. 냉각 시간 연장 또는 이송 시 주의 요망.</p>`);
  }
  $("opinion").innerHTML=op.join("");
  const c1=cond('c');
  $("pCust").textContent=$("fCust").value||"–";$("pProd").textContent=$("fProd").value||"–";$("pBulk").textContent=$("fBulk").value||"–";
  $("pDate").textContent=$("fDate").value||"–";$("pWho").textContent=$("fWho").value||"–";
  $("pRecipe").textContent=`A ${state.w[0]} / B ${state.w[1]} / C ${state.w[2]} % (평균 융점 ${Tm.toFixed(1)}℃), ${$("fCap").value}, 길이 ${L} mm, 매입부 ${E} mm`;
  $("pCond").textContent=`충전 ${c1.Tfill}℃, 서냉 ${$("cSlow").value}분, 냉각 ${c1.Tcold}℃ ${c1.tCold}분`;
  const vb={ok:["적 합","var(--ok)"],warn:["조건부 적합","var(--warn)"],bad:["부 적 합","var(--bad)"]}[J.cls];
  const why=[]; if(!J.pinOK)why.push('핀홀 허용 기준 초과');
  {const a=riskClass(pr.crack),b=riskClass(pr.dent);if(a==='bad')why.push('크랙 발생 예상');else if(a==='warn')why.push('크랙 주의');if(b==='bad')why.push('함몰 발생 예상');else if(b==='warn')why.push('함몰 주의');}
  $("finalV").innerHTML=`<span style="color:${vb[1]}">${vb[0]}</span>`+(why.length?`<div style="font-size:12.5px;font-weight:500;color:var(--muted);margin-top:2px">사유: ${why.join(', ')}</div>`:'');
  const best=drawTernary(p,L,E);
  {const bb=best.found?best:best.alt;
   if(bb){const bp=bb.p.map(v=>(v*100).toFixed(1));
    $("reco").innerHTML=(best.found?'참고(미검증, 실험 필요): 계산상 핀홀이 가장 낮은 조성':'적합 영역이 없습니다. 초과 확률이 가장 낮은 조성(참고, 미검증)은')+` A ${bp[0]} / B ${bp[1]} / C ${bp[2]} % → 핀홀 ${bb.pr.h.toFixed(1)} mm(초과 확률 ${(bb.J.pinP*100).toFixed(0)}%), 크랙 ${(bb.pr.crack*100).toFixed(0)}%, 함몰 ${(bb.pr.dent*100).toFixed(0)}% <button class="btn noprint" id="useBest" style="padding:2px 8px;font-size:11.5px">적용</button>`;
    $("useBest").onclick=()=>{state.w=bb.p.map(v=>+(v*100).toFixed(1));syncInputs();calc();};}
   else $("reco").textContent='현재 모델에서는 권장할 처방이 없습니다.';}
  drawStick(prAdj,J,L,E);$('svg').setAttribute('viewBox',`0 14 200 ${Math.min(326,L*Math.min(250/L,5)+74)}`);
  {const v=$('secV');v.className='secv '+(J.pinOK?'ok':'bad');v.textContent=J.pinOK?'핀홀 적합':'핀홀 부적합';}
  lastVerdict=J;
  if(!light){paintDiag();paintAug();paintPhysNote();simSync();}
}
['jMode','jN'].forEach(id=>$(id).addEventListener('change',()=>calc()));
$('mSel').addEventListener('change',()=>refit());
$("pCal").onclick=()=>{
  $("pKb").value=1; physCache={};
  const c0=cond('r');
  const RS=meas(); if(!RS.length)return;
  const obsMean=RS.reduce((s,r)=>s+(+r.h),0)/RS.length;
  const physMean=RS.reduce((s,r)=>s+physRun(r.p,c0).hp,0)/RS.length;
  $("pKb").value=Math.max(0.2,Math.min(5,obsMean/Math.max(physMean,0.1))).toFixed(2); physCache={}; calc();
};


/* ===== 실측 데이터 편집 ===== */
function saveRuns(){try{localStorage.setItem('ltpred_runs_v13',JSON.stringify(RUNS));}catch(e){}}
function refit(){F=fit();physCache={};paintRunBtns();paintData();calc();}
function paintData(){
  const rows=RUNS.map((r,i)=>`<tr>
    <td class="c"><input value="${r.k}" data-i="${i}" data-f="k" style="width:44px;text-align:center"></td>
    <td class="c"><input type="number" value="${(r.p[0]*100).toFixed(1)}" data-i="${i}" data-f="p0" step="0.5" style="width:58px"></td>
    <td class="c"><input type="number" value="${(r.p[1]*100).toFixed(1)}" data-i="${i}" data-f="p1" step="0.5" style="width:58px"></td>
    <td class="c"><input type="number" value="${(r.p[2]*100).toFixed(1)}" data-i="${i}" data-f="p2" step="0.5" style="width:58px"></td>
    <td class="c"><input type="number" value="${isMeas(r)?r.h:''}" data-i="${i}" data-f="h" step="0.1" style="width:64px" placeholder="미측정"></td>
    <td class="c"><input type="number" value="${r.crack}" data-i="${i}" data-f="crack" step="1" style="width:48px"></td>
    <td class="c"><input type="number" value="${r.dent}" data-i="${i}" data-f="dent" step="1" style="width:48px"></td>
    <td class="c"><input type="number" value="${r.tear==null?'':r.tear}" data-i="${i}" data-f="tear" step="1" style="width:48px" placeholder="–"></td>
    <td class="c"><input type="number" value="${r.n||6}" data-i="${i}" data-f="n" step="1" style="width:48px"></td>
    <td class="c"><input value="${r.memo||''}" data-i="${i}" data-f="memo" style="width:110px"></td>
    <td class="c"><button class="btn" data-del="${i}" style="padding:1px 7px;font-size:11px">삭제</button></td></tr>`).join('');
  $('dataTbl').innerHTML=`<tr><th>런</th><th>A %</th><th>B %</th><th>C %</th><th>핀홀 평균 mm</th><th>크랙 개수</th><th>함몰 개수</th><th>뜯김 개수</th><th>시료 수</th><th>비고</th><th></th></tr>`+rows;
  $('dataTbl').querySelectorAll('input[data-f]').forEach(el=>el.addEventListener('change',e=>{
    const i=+el.dataset.i,f=el.dataset.f,r=RUNS[i];
    if(f==='k')r.k=el.value.trim()||String(i+1); else if(f==='memo')r.memo=el.value;
    else if(f.startsWith('p')){r.p[+f[1]]=(+el.value||0)/100;}
    else if(f==='h'||f==='tear'){r[f]=el.value.trim()===''?null:(+el.value||0);if(f==='h')delete r.hs;}
    else r[f]=+el.value||0;
    saveRuns();setTimeout(refit,0);}));
  $('dataTbl').querySelectorAll('button[data-del]').forEach(b=>b.onclick=()=>{if(meas().length<=3&&isMeas(RUNS[+b.dataset.del]))return;RUNS.splice(+b.dataset.del,1);saveRuns();refit();});
  const mn={lin:"1차",quad:"2차",sc:"특수 3차",fc:"3차(Full cubic)",sq:"특수 4차"}[F.key], nPlan=RUNS.length-F.n;
  const fb=F.want!=='auto'&&F.want!=='fc'&&F.want!==F.key?` 선택한 ${MODELS[F.want].name} 모델은 현재 데이터로 추정할 수 없어 ${mn}로 대체했습니다.`:'';
  const noFc=F.key!=='fc'&&(F.want==='auto'||F.want==='fc')?` 3차(Full cubic)는 추가 실험점을 측정해야 추정할 수 있어, 그때까지는 추정 가능한 모델 중 조정 R²가 가장 높은 ${mn}를 씁니다('3차 모델 추가 실험 계획' 참고).`:'';
  $('dStat').innerHTML=`측정 ${F.n}런`+(nPlan?`(미측정 ${nPlan}줄 제외)`:'')+`, 서로 다른 조성 ${F.d}개 → ${mn} 혼합물 회귀 사용. 핀홀 R² ${F.r2.toFixed(3)}, 조정 R² ${isFinite(F.adj)?F.adj.toFixed(3):'–'}, RMSE ${F.rmse.toFixed(2)} mm.`+fb+noFc+(F.key==='lin'?` 조성이 6개 이상 될 때까지는 직선 추정이라 정밀도가 낮습니다.`:'');
}
function nextKey(){const used=new Set(RUNS.map(r=>r.k));for(let i=0;i<26;i++){const k=String.fromCharCode(65+i);if(!used.has(k))return k;}return 'R'+(RUNS.length+1);}
$('dAdd').onclick=()=>{RUNS.push({k:nextKey(),p:[0.06,0.06,0.06],h:null,n:6,crack:0,dent:0});saveRuns();refit();};
$('dCur').onclick=()=>{RUNS.push({k:nextKey(),p:state.w.map(v=>v/100),h:null,n:6,crack:0,dent:0});saveRuns();refit();};
$('dReset').onclick=()=>{RUNS=RUNS0.map(r=>Object.assign({},r,{p:[...r.p]}));saveRuns();refit();};
$('dExport').onclick=()=>{const csv="run,A,B,C,pinhole_mm,crack,dent,n,memo,tear\n"+RUNS.map(r=>[r.k,(r.p[0]*100).toFixed(2),(r.p[1]*100).toFixed(2),(r.p[2]*100).toFixed(2),isMeas(r)?r.h:'',r.crack,r.dent,r.n||6,(r.memo||'').replace(/,/g,' '),r.tear==null?'':r.tear].join(',')).join('\n');
  const blob=new Blob(["\ufeff"+csv],{type:'text/csv'});const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='충진실험_데이터.csv';a.click();};
$('dImport').addEventListener('change',e=>{const f=e.target.files[0];if(!f)return;const rd=new FileReader();rd.onload=()=>{
  const lines=String(rd.result).replace(/^\ufeff/,'').split(/\r?\n/).filter(l=>l.trim());const out=[];
  for(const l of lines.slice(1)){const c=l.split(',');if(c.length<4||isNaN(+c[1]))continue;out.push({k:c[0],p:[+c[1]/100,+c[2]/100,+c[3]/100],h:(c[4]||'').trim()===''?null:(+c[4]||0),crack:+c[5]||0,dent:+c[6]||0,n:+c[7]||6,memo:c[8]||'',tear:(c[9]||'').trim()===''?null:(+c[9]||0)});}
  if(out.length>=3){RUNS=out;saveRuns();refit();}else alert('유효한 줄이 3개 이상 필요합니다. 열 순서: run,A,B,C,pinhole_mm,crack,dent,n,memo');};rd.readAsText(f);e.target.value='';});

paintData();syncInputs();calc();
if(window.matchMedia){window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change",()=>calc());}
