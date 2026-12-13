const D=window.DATA,A=D.airports,ON=D&&window.CONFIG.charts;
const SHORT=A;
const M=['沿用本月人數','去年同月人數','季節成長算法','線性迴歸','梯度提升（主模型）','決策樹'];
const COL=['#8a8984','#eb6834','#1baf7a','#4a3aa7','#2a78d6','#008300'],GB=4;
const SET={'測試集2':'近期（114/11～115/10）','驗證集':'疫情後・選模型期（114 年 1～10 月）','測試集1':'疫情前（106/5～109/1）'};
const fmt=v=>Math.round(v).toLocaleString(),pct=(v,d=1)=>v.toFixed(d)+'%';
const grade=v=>v>=200000?'A':v>=100000?'B':v>=50000?'C':'D';
const avg=a=>a.reduce((s,v)=>s+v,0)/a.length;
const rowsOf=(s,ap)=>D.rows[s].filter(r=>ap==null||r.ap===ap);
const err=(r,k)=>(r.p[k]-r.a)/r.a*100;
const mape=(rows,f)=>avg(rows.map(r=>Math.abs(f(r)-r.a)/r.a*100));
const M_=(s,k,ap)=>mape(rowsOf(s,ap),r=>r.p[k]);
const table=(h,rows)=>`<div class="scroll"><table><tr>${h.map(x=>`<th>${x}</th>`).join('')}</tr>${rows.map(r=>`<tr>${r.map(x=>`<td>${x}</td>`).join('')}</tr>`).join('')}</table></div>`;
const numbers=(h,rows)=>`<details><summary>看數字</summary>${table(h,rows)}</details>`;
const legend=s=>`<div class="legend">${s.map(x=>`<span><i style="background:${x.c}"></i>${x.n}</span>`).join('')}</div>`;
const svg=(w,h,body,wide=true)=>`<div class="scroll"><svg class="${wide?'wide':''}" viewBox="0 0 ${w} ${h}" role="img">${body}</svg></div>`;
const tip=t=>`data-tip="${t}"`;
function ticks(lo,hi,n=5){const s0=(hi-lo)/n||1,p=10**Math.floor(Math.log10(s0)),s=[1,2,5,10].map(k=>k*p).find(k=>k>=s0),o=[];for(let v=Math.floor(lo/s)*s;v<=hi+s*.999;v+=s)o.push(+v.toFixed(6));return o}
/* 折線圖 */
function lines(labels,series,shade){
  const W=960,H=300,L=62,R=24,T=10,B=30,all=series.flatMap(s=>s.v).filter(v=>v!=null);
  const tk=ticks(Math.min(...all),Math.max(...all)),lo=tk[0],hi=tk[tk.length-1];
  const x=i=>L+(W-L-R)*i/(labels.length-1||1),y=v=>T+(H-T-B)*(1-(v-lo)/(hi-lo));
  let o=tk.map(v=>`<line x1="${L}" x2="${W-R}" y1="${y(v)}" y2="${y(v)}" stroke="#e4e3df"/><text x="${L-6}" y="${y(v)+4}" text-anchor="end">${v/1000}千</text>`).join('');
  if(shade)o+=`<rect x="${x(shade[0])}" y="${T}" width="${x(shade[1])-x(shade[0])}" height="${H-T-B}" fill="#000" opacity=".06"/><text x="${(x(shade[0])+x(shade[1]))/2}" y="${T+14}" text-anchor="middle">疫情期間（不使用）</text>`;
  const step=Math.ceil(labels.length/12);
  labels.forEach((l,i)=>{if(i%step==0)o+=`<text x="${x(i)}" y="${H-8}" text-anchor="middle">${l}</text>`});
  series.forEach(s=>{o+=`<path fill="none" stroke="${s.c}" stroke-width="2" ${s.dash?'stroke-dasharray="5 4"':''} d="${s.v.map((v,i)=>(i?'L':'M')+x(i)+' '+y(v)).join('')}"/>`});
  const w=(W-L-R)/labels.length;
  labels.forEach((l,i)=>{o+=`<rect x="${x(i)-w/2}" y="${T}" width="${w}" height="${H-T-B}" fill="transparent" ${tip(l+'\n'+series.map(s=>s.n+'：'+fmt(s.v[i])).join('\n'))}/>`});
  return legend(series)+svg(W,H,o);
}
/* 橫條圖 */
function bars(items,unit='%',d=2){
  const W=720,L=220,max=Math.max(...items.map(i=>i.v),.0001);
  return svg(W,items.length*34+6,items.map((it,i)=>{const w=(W-L-80)*Math.max(it.v,0)/max,y=i*34+6;
    return `<text x="${L-8}" y="${y+16}" text-anchor="end" fill="#0b0b0b">${it.n}</text><rect x="${L}" y="${y}" width="${w}" height="22" rx="4" fill="${it.hi?'#2a78d6':'#b9b8b2'}" ${tip(it.n+'：'+it.v.toFixed(d)+unit)}/><text x="${L+w+6}" y="${y+16}">${it.v.toFixed(d)}${unit}</text>`}).join(''),false);
}
function periodPred(ap,s,ks){const r=rowsOf(s,ap);
  return lines(r.map(x=>x.m),[{n:'實際',c:'#0b0b0b',v:r.map(x=>x.a)},...ks.map(k=>({n:M[k],c:COL[k],dash:k==0,v:r.map(x=>x.p[k])}))])
   +numbers(['月份','實際',...ks.map(k=>M[k])],r.map(x=>[x.m,fmt(x.a),...ks.map(k=>fmt(x.p[k]))]))}
function hist(vals,curve){
  const W=960,H=300,L=36,B=34,lo=Math.floor(Math.min(...vals)/5)*5,hi=Math.ceil(Math.max(...vals)/5)*5||5;
  const step=Math.max(2.5,Math.ceil((hi-lo)/24/2.5)*2.5),n=Math.ceil((hi-lo)/step)||1,c=Array(n).fill(0);
  vals.forEach(v=>c[Math.min(n-1,Math.floor((v-lo)/step))]++);
  const mu=avg(vals),sd=Math.sqrt(vals.reduce((s,v)=>s+(v-mu)**2,0)/(vals.length-1));
  const pdf=v=>vals.length*step*Math.exp(-.5*((v-mu)/sd)**2)/(sd*Math.sqrt(2*Math.PI)),top=Math.max(...c,curve?pdf(mu):0);
  const x=v=>L+(W-L-10)*(v-lo)/(n*step),y=v=>10+(H-B-10)*(1-v/top);
  let o=`<line x1="${L}" x2="${W-10}" y1="${H-B}" y2="${H-B}" stroke="#bbb"/>`;
  c.forEach((k,i)=>{const a=lo+i*step;o+=`<rect x="${x(a)+1}" y="${y(k)}" width="${x(a+step)-x(a)-2}" height="${H-B-y(k)}" rx="3" fill="#9ec5f4" ${tip('誤差 '+a+'% ～ '+(a+step)+'%\n'+k+' 筆')}/>`});
  ticks(lo,hi,8).filter(v=>v>=lo&&v<=lo+n*step).forEach(v=>o+=`<text x="${x(v)}" y="${H-18}" text-anchor="middle">${v}%</text>`);
  for(const v of ticks(0,top,4).filter(v=>v<=top&&v%1==0))o+=`<text x="${L-6}" y="${y(v)+4}" text-anchor="end">${v}</text>`;
  if(curve){let p='';for(let i=0;i<=120;i++){const v=lo+n*step*i/120;p+=(i?'L':'M')+x(v)+' '+y(pdf(v))}o+=`<path d="${p}" fill="none" stroke="#0b0b0b" stroke-width="2"/>`}
  o+=`<text x="${W/2}" y="${H-2}" text-anchor="middle">預測誤差（正值＝高估，負值＝低估）</text>`;
  const sk=vals.length/((vals.length-1)*(vals.length-2))*vals.reduce((s,v)=>s+((v-mu)/sd)**3,0);
  return svg(W,H,o,false)+`<p class="note">共 ${vals.length} 筆；平均誤差 ${mu.toFixed(1)}%；偏態 ${sk.toFixed(2)}（0 代表左右對稱）。${curve?'黑線是同平均、同標準差的常態分配曲線，僅供比較形狀。':''}</p>`;
}
function box(ap){
  const ks=[0,2,3,4,5],W=900,H=300,L=44,groups=['測試集1','測試集2'];
  const all=groups.flatMap(s=>rowsOf(s,ap).flatMap(r=>ks.map(k=>err(r,k))));
  const tk=ticks(Math.min(...all),Math.max(...all)),lo=tk[0],hi=tk[tk.length-1],y=v=>16+(H-60)*(1-(v-lo)/(hi-lo));
  let o=tk.map(v=>`<line x1="${L}" x2="${W}" y1="${y(v)}" y2="${y(v)}" stroke="${v==0?'#c92f2f':'#e4e3df'}"/><text x="${L-6}" y="${y(v)+4}" text-anchor="end">${v}%</text>`).join(''),rows=[];
  groups.forEach((s,g)=>{const x0=L+20+g*(W-L)/2;
    ks.forEach((k,i)=>{const v=rowsOf(s,ap).map(r=>err(r,k)).sort((a,b)=>a-b),q=p=>{const h=(v.length-1)*p,l=Math.floor(h);return v[l]+((v[l+1]??v[l])-v[l])*(h-l)};
      const q1=q(.25),md=q(.5),q3=q(.75),f=1.5*(q3-q1),inn=v.filter(e=>e>=q1-f&&e<=q3+f),x=x0+i*76;
      o+=`<line x1="${x+22}" x2="${x+22}" y1="${y(inn[0])}" y2="${y(inn[inn.length-1])}" stroke="#52514e"/><rect x="${x}" y="${y(q3)}" width="44" height="${Math.max(1,y(q1)-y(q3))}" fill="${COL[k]}" opacity=".75" ${tip(M[k]+'\n中位數 '+md.toFixed(1)+'%\n中間一半 '+q1.toFixed(1)+'% ～ '+q3.toFixed(1)+'%')}/><line x1="${x}" x2="${x+44}" y1="${y(md)}" y2="${y(md)}" stroke="#fff" stroke-width="2"/>`;
      v.filter(e=>!inn.includes(e)).forEach(e=>o+=`<circle cx="${x+22}" cy="${y(e)}" r="4" fill="none" stroke="#0b0b0b" ${tip('特別大的誤差 '+e.toFixed(1)+'%')}/>`);
      rows.push([s=='測試集1'?'疫情前':'近期',M[k],pct(md),pct(q1),pct(q3)])});
    o+=`<text x="${x0+175}" y="${H-12}" text-anchor="middle" fill="#0b0b0b">${s=='測試集1'?'疫情前（33 個月）':'近期（12 個月）'}</text>`});
  return legend(ks.map(k=>({n:M[k],c:COL[k]})))+svg(W,H,o)+`<p class="note">盒子是中間一半的誤差，白線是中位數，圓圈是特別大的誤差；越靠近紅色 0% 線越好。</p>`+numbers(['期間','方法','中位數','25%','75%'],rows);
}
function histPeople(ap){
  const v=D.history.filter(r=>{const yr=+r[0].split('/')[0];return yr<109||yr>112}).map(r=>r[ap+1]);
  const mn=Math.min(...v),mx=Math.max(...v),tk=ticks(mn,mx,10),step=tk[1]-tk[0],lo=tk[0],n=Math.floor((mx-lo)/step)+1,c=Array(n).fill(0);
  v.forEach(e=>c[Math.min(n-1,Math.floor((e-lo)/step))]++);
  const mu=avg(v),sd=Math.sqrt(v.reduce((s,e)=>s+(e-mu)**2,0)/(v.length-1)),pdf=e=>v.length*step*Math.exp(-.5*((e-mu)/sd)**2)/(sd*Math.sqrt(2*Math.PI));
  const W=960,H=300,L=36,B=34,top=Math.max(...c,pdf(mu)),x=e=>L+(W-L-28)*(e-lo)/(n*step),y=k=>10+(H-B-10)*(1-k/top);
  let o=`<line x1="${L}" x2="${W-10}" y1="${H-B}" y2="${H-B}" stroke="#bbb"/>`;
  c.forEach((k,i)=>{const a=lo+i*step;o+=`<rect x="${x(a)+1}" y="${y(k)}" width="${x(a+step)-x(a)-2}" height="${H-B-y(k)}" rx="3" fill="#9ec5f4" ${tip(fmt(a)+' ～ '+fmt(a+step)+' 人\n'+k+' 個月')}/>`});
  for(let i=0;i<=n;i++){const a=lo+i*step;if(n<=12||i%2==0)o+=`<text x="${x(a)}" y="${H-18}" text-anchor="middle">${a/1000}千</text>`}
  for(const k of ticks(0,top,4).filter(k=>k<=top&&k%1==0))o+=`<text x="${L-6}" y="${y(k)+4}" text-anchor="end">${k}</text>`;
  let pth='';for(let i=0;i<=120;i++){const e=lo+n*step*i/120;pth+=(i?'L':'M')+x(e)+' '+y(pdf(e))}
  o+=`<path d="${pth}" fill="none" stroke="#0b0b0b" stroke-width="2"/><text x="${W/2}" y="${H-2}" text-anchor="middle">每月出境人數</text>`;
  const sk=v.length/((v.length-1)*(v.length-2))*v.reduce((s,e)=>s+((e-mu)/sd)**3,0);
  return svg(W,H,o,false)+`<p class="note">長條越高，代表越多月份落在這個人數範圍。黑線是同平均、同標準差的常態分配曲線，僅供比較形狀。共 ${v.length} 個月（不含 109～112 年疫情期間）；每月平均 ${fmt(mu)} 人；偏態 ${sk.toFixed(2)}（0 代表左右對稱）。</p>`}
function boxPeople(ap){
  const ys={};D.history.forEach(r=>{const yr=+r[0].split('/')[0];if(yr>=109&&yr<=112)return;(ys[yr]=ys[yr]||[]).push(r[ap+1])});
  const yrs=Object.keys(ys).map(Number).sort((a,b)=>a-b),all=yrs.flatMap(k=>ys[k]);
  const tk=ticks(Math.min(...all),Math.max(...all)),lo=tk[0],hi=tk[tk.length-1],W=960,H=320,L=62,B=34;
  const y=v=>12+(H-B-12)*(1-(v-lo)/(hi-lo)),cw=(W-L-10)/yrs.length,bw=Math.min(44,cw*.6),rows=[];
  let o=tk.map(v=>`<line x1="${L}" x2="${W-10}" y1="${y(v)}" y2="${y(v)}" stroke="#e4e3df"/><text x="${L-6}" y="${y(v)+4}" text-anchor="end">${v/1000}千</text>`).join('');
  yrs.forEach((yr,i)=>{const v=[...ys[yr]].sort((a,b)=>a-b),q=p=>{const h=(v.length-1)*p,l=Math.floor(h);return v[l]+((v[l+1]??v[l])-v[l])*(h-l)};
    const q1=q(.25),md=q(.5),q3=q(.75),f=1.5*(q3-q1),inn=v.filter(e=>e>=q1-f&&e<=q3+f),x=L+i*cw+cw/2,mu=avg(v);
    o+=`<line x1="${x}" x2="${x}" y1="${y(inn[0])}" y2="${y(inn[inn.length-1])}" stroke="#52514e"/><rect x="${x-bw/2}" y="${y(q3)}" width="${bw}" height="${Math.max(1,y(q1)-y(q3))}" rx="3" fill="#2a78d6" opacity=".75" ${tip(yr+' 年\n最少 '+fmt(v[0])+'\n最多 '+fmt(v[v.length-1])+'\n平均 '+fmt(mu))}/><line x1="${x-bw/2}" x2="${x+bw/2}" y1="${y(md)}" y2="${y(md)}" stroke="#fff" stroke-width="2"/>`;
    v.filter(e=>!inn.includes(e)).forEach(e=>o+=`<circle cx="${x}" cy="${y(e)}" r="4" fill="none" stroke="#0b0b0b" ${tip(yr+' 年特別的月份：'+fmt(e)+' 人')}/>`);
    o+=`<text x="${x}" y="${H-12}" text-anchor="middle">${yr}</text>`;
    rows.push([yr+' 年'+(yr==115?'（1～10 月）':''),fmt(v[0]),fmt(v[v.length-1]),fmt(mu)])});
  return svg(W,H,o)+`<p class="note">每個盒子是一年各月份的出境人數：盒子越高，代表那一年淡旺季差距越大；盒子越往上，代表那一年人越多。圓圈是特別多或特別少的月份。109～112 年受疫情影響不列入；115 年只有 1～10 月。</p>`+numbers(['年度','最少的月份','最多的月份','每月平均'],rows)}
function gradeGrid(pred,label){
  const months=rowsOf('測試集2',0).map(r=>r.m);let ok=0;
  const body=A.map((a,i)=>`<tr><th>${SHORT[i]}</th>${rowsOf('測試集2',i).map(r=>{const t=grade(r.a),p=pred(r);if(t==p)ok++;
    return `<td class="g${t} ${t==p?'':'bad'}" ${tip(a+' '+r.m+'\n實際 '+t+'（'+fmt(r.a)+'）\n預測 '+p)}>${t==p?t:t+'→'+p}</td>`}).join('')}</tr>`).join('');
  return `<p>${label}：120 次中答對 <b>${ok}</b> 次（${pct(ok/1.2)}）。</p><div class="scroll"><table class="grid"><tr><th></th>${months.map(m=>`<th>${m}</th>`).join('')}</tr>${body}</table></div>
  <p class="note">格子顏色與字母是實際等級：A 20 萬人以上、B 10～20 萬、C 5～10 萬、D 5 萬以下。紅框代表預測與實際不同，「實際→預測」。</p>`;
}
const CLF=[['沿用本月等級',r=>grade(r.p[0])],['梯度提升預測後切等級',r=>grade(r.p[GB])],['隨機森林分類',r=>r.rf],['提升分類',r=>r.hgb]];
const acc=(s,f)=>avg(D.rows[s].map(r=>grade(r.a)==f(r)?100:0));
function nextTable(){return table(['航點','115/10 實際','115/11 預測','增減','預測等級'],A.map((a,i)=>{const n=D.next[i],p=n.p[GB],c=(p/n.last-1)*100;
  return [a,fmt(n.last),`<b>${fmt(p)}</b>`,(c>0?'▲ ':'▼ ')+pct(Math.abs(c)),grade(p)]}))+`<p class="note">115 年 11 月尚無實際值可核對。</p>`}
const mapeBars=(s,ks=[0,1,2,3,4,5])=>bars(ks.map(k=>({n:M[k],v:M_(s,k),hi:k==GB})));
function importance(){const name={si:'往年同月通常增減多少',mom:'最近一個月的變化',lp:'目前的人數規模','航點(10個虛擬變數)':'是哪一個航點',ms:'月份',mc:'月份'},s={};
  D.imp.forEach(i=>s[name[i.f]||i.f]=(s[name[i.f]||i.f]||0)+i.v*100);
  return bars(Object.entries(s).sort((a,b)=>b[1]-a[1]).map(([n,v])=>({n,v,hi:true})))+`<p class="note">數字是「把這項資訊打亂後，誤差增加幾個百分點」，越大代表模型越依賴它。不代表因果關係。</p>`}
const snBars=()=>Object.keys(SET).map(s=>`<h4>${SET[s]}</h4>`+bars([3,6].map(m=>({n:m+' 個月前的人數',v:mape(D.rows[s],r=>r['sn'+m])})).concat({n:'12 個月前（去年同月）',v:M_(s,1),hi:true}))).join('');
function heat(){return `<div class="scroll"><table class="grid"><tr><th></th>${rowsOf('測試集2',0).map(r=>`<th>${r.m}</th>`).join('')}</tr>${A.map((a,i)=>`<tr><th>${SHORT[i]}</th>${rowsOf('測試集2',i).map(r=>{const e=err(r,GB),o=Math.min(Math.abs(e)/30,1)*.8;
  return `<td style="background:rgba(${e>0?'227,73,72':'42,120,214'},${o})" ${tip(a+' '+r.m+'\n實際 '+fmt(r.a)+'\n預測 '+fmt(r.p[GB]))}>${e>0?'+':''}${e.toFixed(0)}</td>`}).join('')}</tr>`).join('')}</table></div><p class="note">數字是誤差%。紅色代表高估，藍色代表低估，顏色越深差越多。</p>`}
function overfit(){const k={SG:2,ridge:3,gb:4,tree:5};return table(['方法','訓練時誤差','近期測試誤差','差距'],Object.entries(k).map(([key,i])=>{const a=D.train['測試集2'][key],b=M_('測試集2',i);return [M[i],pct(a,2),pct(b,2),(b-a).toFixed(2)+' 個百分點']}))+'<p class="note">訓練時看過的資料誤差較小是正常的；差距越大，代表越可能「死記」了訓練資料。</p>'}
function confusion(){return '<h4>近期資料各分類方法答對比例</h4>'+bars(CLF.map(([n,f],i)=>({n,v:acc('測試集2',f),hi:i==1})),'%',1)+CLF.map(([n,f])=>`<h4>${n}</h4>`+table(['實際＼預測','A','B','C','D'],[...'ABCD'].map(t=>[t,...[...'ABCD'].map(p=>D.rows['測試集2'].filter(r=>grade(r.a)==t&&f(r)==p).length)]))).join('')}
function tree(){const name={mom:'最近一個月增減',lp:'人數規模指標',ms:'月份指標（正弦）',mc:'月份指標（餘弦）',si:'往年同月增減倍數',tw_off:'台灣放假天數',tw_long:'台灣最長連休',tw_cny:'是否春節',tw_hol:'台灣國定假日天數',dst_hol:'目的地假日天數',has_hol:'有假期資料'};
  const node=t=>t.f?`<li>如果「${name[t.f]||t.f}」≤ ${t.th}<ul>${node(t.l)}</ul></li><li>否則（大於 ${t.th}）<ul>${node(t.r)}</ul></li>`:`<li>→ 下月約為本月的 <b>${t.v}</b> 倍（依據 ${t.n} 筆歷史資料）</li>`;
  return `<p>以東京成田為例（為方便閱讀只畫三層）：</p><ul>${node(D.tree)}</ul>`}
function roc(){const L=[['rf','隨機森林分類','#2a78d6'],['hgb','提升分類','#eb6834'],['ap','只看航點（比較基準）','#8a8984']];
  const W=420,x=v=>46+v*360,y=v=>12+(1-v)*360;
  let o=[0,.25,.5,.75,1].map(v=>`<line x1="46" x2="406" y1="${y(v)}" y2="${y(v)}" stroke="#e4e3df"/><text x="40" y="${y(v)+4}" text-anchor="end">${v}</text><text x="${x(v)}" y="390" text-anchor="middle">${v}</text>`).join('')
   +`<line x1="46" y1="372" x2="406" y2="12" stroke="#bbb" stroke-dasharray="3 4"/>`;
  L.forEach(([k,n,c])=>{const r=D.roc[k];o+=`<path fill="none" stroke="${c}" stroke-width="2" ${k=='ap'?'stroke-dasharray="6 4"':''} d="${r.fpr.map((v,i)=>(i?'L':'M')+x(v)+' '+y(r.tpr[i])).join('')}" ${tip(n+'\nAUC '+r.auc)}/>`});
  o+=`<text x="226" y="410" text-anchor="middle">誤判比例 →</text><text x="12" y="192" text-anchor="middle" transform="rotate(-90 12 192)">抓對比例 →</text>`;
  const ok={rf:pct(acc('測試集2',CLF[2][1])),hgb:pct(acc('測試集2',CLF[3][1])),ap:'—'};
  return legend(L.map(([k,n,c])=>({n:n+'　AUC '+D.roc[k].auc,c})))+`<div style="max-width:520px">${svg(W,416,o,false)}</div>`
   +table(['模型','平均 AUC','A 級','B 級','C 級','D 級','答對比例'],L.map(([k,n])=>{const r=D.roc[k];return [n,r.auc,...[...'ABCD'].map(g=>r.by[g]),ok[k]]}))
   +'<p class="note">近期 10 個航點、12 個月共 120 筆合併計算。每個等級分別算「是不是這一級」，再取平均。曲線越靠左上角越好，AUC 1 為完美、0.5 等於亂猜。各航點人數規模差很多，只看航點就能猜對大部分等級，所以 AUC 偏高，請和虛線基準比較。主模型（梯度提升後分級）不輸出各等級機率，未列入。</p>'}
function gbRidge(){const RI=3,rows=A.map((a,i)=>{const g=M_('測試集2',GB,i),l=M_('測試集2',RI,i),d=g-l;
  return [a,pct(g,2),pct(l,2),Math.abs(d)<0.1?'相近':d>0?'線性迴歸':'<b>梯度提升</b>']});
  return table(['航點','梯度提升','線性迴歸','誤差較低者'],rows)+`<p class="note">近期（114/11～115/10）各航點 12 個月的平均誤差；兩者相差不到 0.1 個百分點標為「相近」。全部航點平均：梯度提升 ${pct(M_('測試集2',GB),2)}、線性迴歸 ${pct(M_('測試集2',RI),2)}。</p>`}
/* 頁面 */
let tab='總覽',ap=0,period='測試集2',shown=[0,4],openFaq=null;
const sel=()=>`<select data-s="ap">${A.map((a,i)=>`<option value="${i}" ${i==ap?'selected':''}>${a}</option>`).join('')}</select>`;
const per=()=>`<select data-s="period">${Object.entries(SET).map(([k,v])=>`<option value="${k}" ${k==period?'selected':''}>${v}</option>`).join('')}</select>`;
const card=(id,title,desc,body)=>ON[id]===false?'':`<section class="card"><h2>${title}</h2><p class="note">${desc}</p>${body()}</section>`;
function overview(){const g=M_('測試集2',GB),m=M_('測試集2',0);
 return `<div class="kpis"><div class="card">近期預測平均誤差<b>約 ${g.toFixed(0)}%</b><span class="note">實際 10 萬人時，平均約差 ${fmt(g*1000)} 人</span></div>
 <div class="card">比「直接用本月人數」<b>少 ${(m-g).toFixed(1)} 個百分點</b><span class="note">${pct(m)} → ${pct(g)}</span></div>
 <div class="card">下月等級判斷答對<b>${pct(acc('測試集2',CLF[1][1]),0)}</b><span class="note">沿用本月等級為 ${pct(acc('測試集2',CLF[0][1]),0)}，差距很小</span></div></div>`
 +card('next','① 下個月（115 年 11 月）預測','依梯度提升模型。<span class="disclaimer">※ 依機器學習所提供數據進行數據建模預測之分析，僅提供做為參考。</span>',nextTable)
 +card('series','② 預測和實際差多少','黑線是實際人數；藍線越貼近黑線越準。虛線是直接沿用本月人數。',()=>`<div class="controls">${sel()}${per()}</div>`+periodPred(ap,period,[0,4]))
 +card('mape','③ 各方法的平均誤差（近期）','越短越好。藍色是本站採用的主模型。',()=>mapeBars('測試集2')+'<p class="note">線性迴歸近期略低，但主模型是依疫情後・選模型期（114 年）的結果挑選的，沒有看著近期結果改選。梯度提升和「季節成長算法」的差距在統計上無法區分。</p>')
 +card('importance','④ 模型主要參考哪些資訊','',importance)
 +card('grades','⑤ 等級分類預測','每一格是一個航點的一個月份。<span class="explain">（此分類的等級是依據交通部民用航空局統計月報中，各航點民國 100 年起的出境載客人數（不含疫情期間），由梯度提升模型參考本月人數、本月比上月的增減、預測月份、航點，以及往年同月的平均增減幅度，先推估下月出境人數，再依人數分級：A 20 萬人以上、B 10～20 萬、C 5～10 萬、D 5 萬以下。結果僅供參考。實際結果會受當月實際產出數據影響而有些微差異，可待實際數據公布後，作為事後補充與判定修正的依據。）</span>',()=>gradeGrid(CLF[1][1],'梯度提升預測後切等級'))}
function airport(){return `<div class="card"><div class="controls">${sel()}</div><p>${A[ap]}近期平均誤差 <b>${pct(M_('測試集2',GB,ap))}</b>；直接用本月人數為 ${pct(M_('測試集2',0,ap))}。</p></div>`
 +card('history','歷年出境人數','民國 100 年 1 月～115 年 10 月。',()=>{const lab=D.history.map(r=>r[0]);return lines(lab,[{n:'實際',c:'#2a78d6',v:D.history.map(r=>r[ap+1])}],[lab.indexOf('109/2'),lab.indexOf('112/3')])})
 +card('airportPred','預測與實際','可切換期間。',()=>`<div class="controls">${per()}</div>`+periodPred(ap,period,[0,4]))
 +card('hist',`${A[ap]}每月出境人數直方圖與常態分配`,'看各月份出境人數多集中在哪個範圍。可用下方選單切換機場；不同機場的刻度不同。',()=>`<div class="controls">${sel()}</div>`+histPeople(ap))
 +card('box',`${A[ap]}每年出境人數盒鬚圖`,'看每年各月份出境人數的高低範圍。可用下方選單切換機場；不同機場的縱軸刻度不同。',()=>`<div class="controls">${sel()}</div>`+boxPeople(ap))}
function compare(){return card('compareLine','切換不同方法比較','勾選要顯示的方法。這裡僅供比較，建議不要依單一航點挑模型。',()=>`<div class="controls">${sel()}${per()}</div><div class="controls">${M.map((n,k)=>`<button data-k="${k}" class="${shown.includes(k)?'on':''}">${n}</button>`).join('')}</div>`+periodPred(ap,period,shown))
 +`<section class="card"><h2>各方法平均誤差</h2><p class="note">越小越好。</p>${table(['方法',...Object.values(SET)],M.map((n,k)=>[n,...Object.keys(SET).map(s=>pct(M_(s,k),2))]))}
 <h2>各航點（近期）</h2>${table(['航點',...M],A.map((a,i)=>[a,...M.map((n,k)=>pct(M_('測試集2',k,i)))]))}
 <h2>分類答對比例</h2>${table(['方法',...Object.values(SET)],CLF.map(([n,f])=>[n,...Object.keys(SET).map(s=>pct(acc(s,f)))]))}</section>`
 +card('modelBars','各模型的平均誤差（三個期間）','越短越好，藍色是主模型。梯度提升和線性迴歸在三個期間都低於三種簡單算法（差距有大有小）；梯度提升有兩個期間最低，近期則是線性迴歸略低。',()=>['測試集2','驗證集','測試集1'].map(s=>`<h4>${SET[s]}</h4>`+mapeBars(s)).join(''))}
const F=(id,q,a,chart,fn)=>({id,q,a,chart,fn});
const FAQ=()=>[
['資料',[F('src','資料哪裡來？','交通部民用航空局《民航統計月報》表 33-1「臺灣桃園國際機場國際及兩岸定期航線班機載客率－按航點分」的出境載客人數。'),
 F('def','人數代表什麼？','從桃園機場搭定期航班出境、飛往該航點的人次。不含包機，也不是該機場的總旅客數。曼谷蘇凡納布只計蘇凡納布機場，不含廊曼機場。'),
 F('ten','為什麼是這 10 個航點？','以 115 年 10 月桃園出境前 20 大航點為範圍，挑 10 個亞洲知名機場。不代表前 10 名，早年也不一定熱門。'),
 F('covid','為什麼拿掉 109/2～112/3？','疫情期間人數異常，不能代表平常的旅遊行為。是依事件排除，不是依預測好壞挑月份；因此模型無法預測這類突發事件。')]],
['方法',[F('grade','A～D 怎麼分？','每月出境 20 萬人以上 A、10～20 萬 B、5～10 萬 C、5 萬以下 D。'),
 F('how','模型怎麼預測？','先預測「下個月是本月的幾倍」，再乘上本月人數。主要參考往年同月的增減幅度、目前人數和最近一個月的變化。'),
 F('why','為什麼選梯度提升？','在疫情後・選模型期（114 年）的資料上誤差最小。近期資料上線性迴歸略低，但看過測試結果再換，等於看著答案選。','valid',()=>mapeBars('驗證集')),
 F('gbridge','近期線性迴歸的誤差比較低，為什麼還是選梯度提升？','主模型是在「疫情後・選模型期」（114 年 1～10 月）選出的：當時梯度提升誤差 '+pct(M_('驗證集',GB),2)+'，線性迴歸 '+pct(M_('驗證集',3),2)+'，梯度提升較低。近期（114/11～115/10）是最後的考試，看了考試成績再換模型，等於看著答案選，測試結果就不公正了。近期兩者只差 '+(M_('測試集2',GB)-M_('測試集2',3)).toFixed(2)+' 個百分點，且只有 12 個月，不足以判斷誰較好；疫情前則是梯度提升較低（'+pct(M_('測試集1',GB),2)+' 對 '+pct(M_('測試集1',3),2)+'）。下表逐航點比較：線性迴歸較低的航點較多，但差距都不大，整體來說兩者表現相近。','gbRidge',gbRidge),
 F('sn','為什麼看去年同月，不是 3 或 6 個月前？','3、6 個月前通常是不同的旅遊季節，整體誤差更大。','sn',snBars),
 F('hol','有考慮假期、颱風、票價嗎？','假期試過，但主模型加入後在疫情後・選模型期的資料上沒有比較好，所以沒用。颱風、票價、航班數沒有納入。也沒有使用 LSTM。'),
 F('tree','決策樹是怎麼判斷的？','一連串「是／否」的問題，最後給出一個倍數。它不是主模型，放在這裡幫助理解。','tree',tree)]],
['準確度',[F('acc','預測準不準？','近期平均誤差約 '+M_('測試集2',GB).toFixed(0)+'%。這是「誤差」，越小越好，不能換算成「準確率 94%」。'),
 F('dist','誤差大多落在什麼範圍？','近期約 '+pct(avg(D.rows['測試集2'].map(r=>Math.abs(err(r,GB))<=10?100:0)),0)+' 的預測誤差在 ±10% 內，但最大可超過 30%。','dist',()=>hist(D.rows['測試集2'].map(r=>err(r,GB)),false)),
 F('season','比簡單的季節算法好嗎？','近期略低（'+pct(M_('測試集2',GB),2)+' 對 '+pct(M_('測試集2',2),2)+'），但只有 12 個月，統計上無法區分。'),
 F('histall','各航點的「預測誤差」分布（直方圖與常態分配）','用來看主模型在每個航點通常差多少、比較常高估還是低估。長條是梯度提升的預測誤差（疫情前 33 筆加近期 12 筆，共 45 筆），越集中在 0% 附近越好；黑線是同平均、同標準差的常態分配曲線。這和「機場分析」頁的人數直方圖不同：那張看人數，這張看預測差多少。各圖刻度不同。','histAll',()=>A.map((a,i)=>`<h4>${a}</h4>`+hist([...rowsOf('測試集1',i),...rowsOf('測試集2',i)].map(r=>err(r,GB)),true)).join('')),
 F('boxall','各航點、各方法的「預測誤差」比較（盒鬚圖）','用來比較 5 種方法在每個航點的預測穩不穩定：盒子越扁、越貼近紅色 0% 線，代表誤差越小越穩定；圓圈是特別大的誤差。分疫情前和近期兩段。這和「機場分析」頁的人數盒鬚圖不同：那張看人數，這張看預測差多少。各圖刻度不同。','boxAll',()=>A.map((a,i)=>`<h4>${a}</h4>`+box(i)).join('')),
 F('over','有沒有過擬合？','有輕度過擬合：訓練時誤差比測試時小。','overfit',overfit),
 F('clf','分類方法差多少？','近期各方法答對比例很接近，不能說哪個明顯較好。','confusion',confusion),
 F('roc','兩種分類模型的評分比較（ROC 曲線）','比較隨機森林分類和提升分類分辨 A～D 等級的能力。','roc',roc),
 F('fair','近期測試是否完全公正？','不完全。「往年同月增減幅度」這項資訊是看過初步結果後才加入的；之後可用新月份的資料再檢驗。')]],
['看起來奇怪的地方',[
 F('pvg','上海浦東 115 年 2、3 月為什麼一高估一低估約 34%？','2 月人數沒有像預期增加，3 月反而大增。推測和春節時間不固定有關（未查證）。'),
 F('kix','大阪 107 年 9 月為什麼掉一半？','時間點和燕子颱風造成關西機場關閉吻合（推測，資料未記錄原因）。模型高估約一倍，因為它不知道突發事件。'),
 F('drop','其他大幅下跌的月份？','首爾 104 年 6 月（時間吻合南韓 MERS 疫情）、成田與大阪 100 年 4 月（311 地震後）、曼谷蘇凡納布 100 年 11 月（泰國水災）、香港 108 年 9 月（社會運動期間）。以上皆為依時間推測，未查證。'),
 F('sep','為什麼 9 月往下掉？','近三年（113～115 年）9 月的出境人數都比 8 月少，推測與暑假結束後進入淡季有關（未查證原因）。'),
 F('norm','成田預測很準，為什麼誤差不像常態分配？','「準不準」看誤差大小；「是不是常態分配」看誤差的分布形狀，兩者不同。本模型也不需要誤差符合常態。'),
 F('few','為什麼誤差直方圖不平滑？','每個航點的測試資料只有 45 筆，近期更只有 12 筆。')]],
['使用限制',[F('far','可以預測半年或一年後嗎？','不行，只做下一個月。'),F('use','可以拿來決定機票或行程嗎？','不建議，這是學習專題。'),
 F('upd','資料多久更新？','目前固定到民國 115 年 10 月。之後取得新月報時可加入，並核對先前的預測。')]]];
function faq(){return FAQ().map(([g,l])=>`<section class="card"><h2>${g}</h2>${l.map(f=>`<details id="q-${f.id}" data-q="${f.id}" ${openFaq==f.id?'open':''}><summary>${f.q}</summary><p>${f.a}</p>${f.chart&&ON[f.chart]!==false?'<div class="chart"></div>':''}</details>`).join('')}</section>`).join('')}
function about(){return `<section class="card"><h2>資料與切分</h2>${table(['用途','期間','說明'],[['訓練','100/1～106/4、112/4～113/12','讓模型學習'],['疫情後・選模型期','114/1～114/10','選擇方法和參數'],['測試（疫情前）','106/5～109/1','只用更早的資料訓練'],['測試（近期）','114/11～115/10','主要結論依據'],['不使用','109/2～112/3','疫情期間']])}
<h2>方法一覽</h2>${table(['方法','英文原名','白話說明'],[['沿用本月人數','Persistence (Naive Forecast)','下月＝本月'],['去年同月人數','Seasonal Naive (12 months)','下月＝去年同一個月'],['季節成長算法','Seasonal Growth Ratio','本月人數 × 往年同期平均增減倍數'],['線性迴歸','Ridge Regression','每個航點用一條加權公式'],['梯度提升（主模型）','Gradient Boosting Regressor','很多棵小決策樹逐步修正誤差'],['決策樹','Decision Tree Regressor','一連串是非題'],['隨機森林分類','Random Forest Classifier','直接猜下月等級 A～D'],['提升分類','Histogram-based Gradient Boosting Classifier','直接猜下月等級 A～D']])}</section>`}
const PAGES={'總覽':overview,'機場分析':airport,'模型比較':compare,'常見問題':faq,'資料與方法':about};
function fill(d){const f=FAQ().flatMap(x=>x[1]).find(x=>x.id==d.dataset.q),c=d.querySelector('.chart');if(c&&!c.innerHTML)c.innerHTML=f.fn()}
function render(){document.getElementById('nav').innerHTML=Object.keys(PAGES).map(n=>`<button data-t="${n}" class="${n==tab?'on':''}">${n}</button>`).join('');
  const m=document.getElementById('main');m.innerHTML=PAGES[tab]();
  m.querySelectorAll('details[data-q]').forEach(d=>{d.addEventListener('toggle',()=>{if(d.open)fill(d)});if(d.open)fill(d)})}
document.addEventListener('click',e=>{const b=e.target.closest('button');if(!b)return;
  if(b.dataset.t){tab=b.dataset.t;openFaq=null;render();scrollTo(0,0)}
  else if(b.dataset.faq){tab='常見問題';openFaq=b.dataset.faq;render();document.getElementById('q-'+openFaq).scrollIntoView()}
  else if(b.dataset.k){const k=+b.dataset.k;shown=shown.includes(k)?shown.filter(x=>x!=k):[...shown,k].sort();render()}});
document.addEventListener('change',e=>{const s=e.target.dataset.s;if(!s)return;const y=scrollY;if(s=='ap')ap=+e.target.value;else period=e.target.value;render();scrollTo(0,y)});
const T_=document.getElementById('tip');
document.addEventListener('pointermove',e=>{const t=e.target.closest&&e.target.closest('[data-tip]');if(!t){T_.style.display='none';return}
  T_.textContent=t.getAttribute('data-tip');T_.style.display='block';T_.style.left=Math.min(e.clientX+12,innerWidth-T_.offsetWidth-6)+'px';T_.style.top=Math.min(e.clientY+12,innerHeight-T_.offsetHeight-6)+'px'});
render();
