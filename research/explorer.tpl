<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>RoomFlight · 同一时刻的候选动作</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f6f7;color:#173346;font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1160px;width:94%;margin:40px auto 80px}
h1,h2{line-height:1.35;margin:9px 0}h1{font-size:clamp(28px,4vw,42px);letter-spacing:-.05em}h2{font-size:21px}
small,label,p{color:#435e6b}p{margin:10px 0 17px}small{font-size:13px}.kicker{font-weight:bold;color:#046b6a;letter-spacing:.11em;font-size:13px}
section{margin:16px 0;border:1px solid #d6e0e3;border-radius:12px;background:white;padding:clamp(14px,2vw,26px)}.controls{display:flex;gap:12px;flex-wrap:wrap}
label{font-size:13px}select,button{display:block;line-height:1.35;font-family:inherit;font-size:15px;background:white;border:1px solid #b6c8d1;color:#173346;border-radius:6px;height:39px;margin-top:3px;padding:6px 11px;max-width:100%}
button{background:#076b68;color:white;cursor:pointer;border-color:transparent}button:hover{background:#095554}.scene{margin-bottom:14px;align-items:end}
.share{align-items:center}.share input{flex:1 1 210px;min-width:0;height:39px;padding:6px 11px;border:1px solid #b6c8d1;border-radius:6px;font:14px system-ui}
.share button{margin:0}#shareStatus{display:block;margin-top:6px}
@media(max-width:480px){.controls.share{flex-wrap:nowrap;gap:6px}.share input,.share button{font-size:13px;padding-inline:6px}.share button{flex-shrink:0}}
.cards{display:grid;grid-template-columns:minmax(270px,35%) minmax(0,1fr);gap:22px;align-items:start}
.callout{color:#14454a;background:#e9f6f2;border-left:4px solid #178d79;border-radius:4px;padding:13px 16px;margin:17px 0 8px}
.warm{background:#fff3eb;border-color:#b35335;color:#994425}.box{background:#f3f7f8;border-radius:10px;padding:8px 12px;margin:12px 0}svg{width:100%;display:block}svg text{font:13px system-ui,"Microsoft YaHei",sans-serif;fill:#294459}
.scroller{overflow-x:auto}table{font-size:14px;min-width:560px;border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;margin:12px 0}
td,th{padding:9px 6px;text-align:right;border-bottom:1px solid #e2eaed;white-space:nowrap}th{color:#345262;background:#f3f6f7}
th:first-child,td:first-child{text-align:left}.ok{color:#05726b}.bad{color:#b54729}.selected{background:#e1f4ee;font-weight:bold}.badge{font-size:11px;background:#455e88;color:white;padding:3px 5px;border-radius:4px;margin-left:5px}
.bar{display:inline-block;height:7px;background:#5581a2;vertical-align:middle;margin-right:7px;border-radius:9px}.selected .bar{background:#068570}a{color:#006868}
@media(max-width:880px){.cards{grid-template-columns:minmax(0,1fr)}.cards>div{min-width:0}.box{max-width:420px;margin:auto}main{margin-top:22px}.controls{gap:10px}.scene button{font-size:13px}table{font-size:13px}}
</style>
<main>
<div class="kicker">ROOMFLIGHT　 /　实验 02　 /　分叉模拟</div>
<h1>同一个起点，换个动作会发生什么？</h1>
<p>每一行都是实际重跑过的候选动作。控制变量是横向指令，单位为米每秒。向左为负，向右为正。分数越低，规划器越倾向于选择该动作。</p>
<div class="controls share">
<button id="copyView">复制复现码</button>
<input id="viewCode" aria-label="复现码或样例链接" autocomplete="off" spellcheck="false" placeholder="粘贴复现码或链接">
<button id="loadView">载入设置</button>
</div>
<small id="shareStatus" role="status"></small>
<section id="pairPanel">
<div class="kicker">换口令实验　 /　独立复核</div>
<h2>只换口令，两个房间都能飞对吗？</h2>
<p>每对实验从同一张画面开始，一次去亮灯房间，一次去关灯房间。统一用 9 个速度，首选保持 1.2 秒，随后交给直接策略。两次都成功才算通过。</p>
<div class="controls scene">
<label>复核场景<select id="pc"><option value="clean">普通</option><option value="shift">暗光窄门</option></select></label>
<label>复核布局<select id="pl"></select></label>
<label>亮灯位置<select id="pb"><option value="0">右侧</option><option value="1">左侧</option></select></label>
<button id="nextPair">下一对口令</button></div>
<div class="scroller"><table><thead><tr><th>选择依据</th><th id="litTitle">去亮灯房间</th><th id="darkTitle">去关灯房间</th><th>本对</th><th>全部通过对数</th></tr></thead><tbody id="pairs"></tbody></table></div>
<small>“当前指令”取最接近直接策略指令的网格速度。“修正量”指将来还需要的横向指令大小，合并两项时保留原惩罚系数 0.25。模拟后继只用于诊断。窄屏可横滑表格。</small>
</section>
<h2>回到主实验，逐个查看候选动作</h2>
<p>下面是另一批布局，编号与复核实验相互独立。除了 9 个固定速度，还加入直接策略的原始指令。点样例按钮可以跨场景、跨时刻寻找反例。</p>
<section>
<div class="controls scene">
<label>场景<select id="c"><option value="clean">普通</option><option value="shift">暗光窄门</option></select></label>
<label>观察时刻<select id="t"><option value="0">起点</option><option value="32">3.2 秒</option></select></label>
<label>布局编号<select id="l"></select></label>
<label>亮灯位置<select id="b"><option value="0">右侧</option><option value="1">左侧</option></select></label>
<label>目标房间<select id="g"><option value="lit">亮灯</option><option value="dark">关灯</option></select></label>
<button id="example">找一例有路可走却选错</button>
</div>
<div class="controls">
<label>估计后果的方法<select id="model"><option value="three">三步训练头</option><option value="one">单步训练头</option><option value="kin">运动学后继图像</option><option value="sim">物理仿真后继图像</option><option value="raw">直接策略</option></select></label>
<label>偏离直接指令的惩罚系数<select id="lam"><option value="0.25">0.25　原设定</option><option value="0">0　不惩罚</option><option value="1">1　加强惩罚</option></select></label>
<label>首选动作执行多长<select id="outcome"><option value="h">1.2 秒后交回直接策略</option><option value="p">0.1 秒后交回直接策略</option></select></label>
</div>
<div class="callout" aria-live="polite" id="finding"></div>
<small>两种后继图像均依赖仿真真值，只能用来诊断。改执行时长仅切换观察的终局，不会修改预测器的打分时域。</small>
</section>
<section class="cards">
<div><h2>候选动作带来的位移</h2><p id="caption"></p><div class="box"><svg viewBox="0 0 370 365" id="map" role="img" aria-label="候选动作的前1.2秒水平轨迹"></svg></div>
<small>俯视图。点为取样位置，连线仅辅助阅读。青色表示首选，灰色为其余候选。轨迹固定显示长分支前 1.2 秒。提前接触后不再绘制。</small></div>
<div><h2>候选评分与最终结局</h2>
<div class="scroller"><table><thead><tr><th>指令</th><th>预测修正代价</th><th>惩罚</th><th>总分</th><th>长分支</th><th>短分支</th></tr></thead><tbody id="rows"></tbody></table></div>
<small>“直接”为未加搜索时的策略指令。选择直接策略时固定以原惩罚项复原该指令，不用预测。相同速度合并，平分取原槽位在前者。缺失表示目标时点已经接触或运动学视点越界，该组不选首位。实际终局沿用原评价规则。</small>
</div>
</section>
<section><h2>当前方法在同场景、同时刻的全部 192 个任务</h2>
<div id="batch"></div><small>统计只包含所有候选均可打分的任务。样例按钮按布局顺序寻找反例，不用于估计失败比例。选择某个候选后统一交给直接策略，和每 0.1 秒重复规划是不同实验。</small></section>
<a href="https://github.com/shentonyan/RoomFlight-JEPA/tree/main/research">查看实验报告和源码</a>　·　<a href="https://github.com/shentonyan/RoomFlight-JEPA/blob/main/research/results/branches.csv">原始 CSV</a>
</main>
<script>
const data=@@DATA@@, $=id=>document.getElementById(id);
const labels={success:'成功',wrong:'错门',collision:'碰撞',timeout:'超时'};
$('l').innerHTML=Array.from({length:48},(_,i)=>'<option>'+i+'</option>').join('');
const same=r=>['c','l','g','b','t'].every(k=>String(r[k])===$(k).value);
function calculate(r){
 const m=$('model').value, l=Number($('lam').value);
 const list=r.choices.map(a=>{
 const q=m==='raw'?0:a[m], p=Math.fround(Math.fround(a.a)*(m==='raw'?1:l/.25));
 return {...a,q,pn:p,score:q===null?null:Math.fround(Math.fround(q)+p)};
 });
 const choice=list.some(a=>a.score===null)?null:list.reduce((a,b)=>a.score<=b.score?a:b);
 return {list,choice};
}
function map(r,selected){
 const X=x=>185+x*42,Y=y=>78-y*42;
 let s='<rect x="17" y="21" width="336" height="330" rx="6" fill="white" stroke="#d8e5e8"/>';
 let target=(r.b===1)===(r.g==='lit')?0:1;
 r.doors.forEach(([x,w],i)=>{
 s+='<rect x="'+(i?186:18)+'" y="22" width="166" height="54" fill="'+((i===0)===(r.b===1)?'#fff3d2':'#e4ebf4')+'"/><text x="'+(i?268:100)+'" y="55" text-anchor="middle">'+(i===target?'目标房间':'另一房间')+'</text>';
 });
 s+='<path d="M17 78H353" stroke="#405f76" stroke-width="6"/>';
 r.doors.forEach(([x,w],i)=>{s+='<path d="M'+X(x-w/2)+' 78h'+w*42+'" stroke="'+(i===target?'#13947d':'#acbecd')+'" stroke-width="7"/>'});
 const id=selected?.i;
 for(const a of [...r.choices].sort((u,v)=>Number(u.i===id)-Number(v.i===id))){
 const path=[[r.x,r.y],...a.path.filter(d=>d[0]!==null)],col=a.i===id?'#05796b':'#bccdd5';
 s+='<polyline points="'+path.map(([x,y])=>X(x)+','+Y(y)).join(' ')+'" stroke="'+col+'" stroke-width="'+(a.i===id?3:1.5)+'" fill="none"/>';
 if(a.i===id)for(const [x,y] of path)s+='<circle cx="'+X(x)+'" cy="'+Y(y)+'" r="3" fill="#06786a"/>';
 }
 s+='<circle cx="'+X(r.x)+'" cy="'+Y(r.y)+'" r="6" fill="#153b53"/>';
 $('map').innerHTML=s;
}
function display(){
 $('lam').disabled=$('model').value==='raw';
 const r=data.find(same),{list,choice}=calculate(r),f=$('outcome').value;
 const ok=a=>a[f]==='success', n=list.filter(ok).length;
 $('finding').className='callout'+(!choice||!ok(choice)?' warm':'');
 $('finding').textContent=choice?'首选 '+choice.v.toFixed(3)+' m/s，结局为'+labels[choice[f]]+'。该状态共 '+list.length+' 个不同速度，其中 '+n+' 个能完成任务。':'部分后继图像不可用，该父状态不参与这一评分方法的首选比较。';
 $('caption').textContent='目标在'+((r.b===1)===(r.g==='lit')?'左':'右')+'侧。起点距门墙 '+(-r.y).toFixed(2)+' 米。';
 map(r,choice);
 const max=Math.max(.000001,...list.map(a=>a.score||0));
 const end=x=>'<td class="'+(x==='success'?'ok':'bad')+'">'+labels[x]+'</td>';
 $('rows').innerHTML=list.map(a=>'<tr class="'+(a.i===choice?.i?'selected':'')+'"><td>'+a.v.toFixed(3)+(a.raw?'<span class="badge">直接</span>':'')+'</td><td>'+(a.q===null?'缺失':a.q.toFixed(4))+'</td><td>'+a.pn.toFixed(4)+'</td><td>'+(a.score===null?'—':'<i class="bar" style="width:'+50*a.score/max+'px"></i>'+a.score.toFixed(4))+'</td>'+end(a.h)+end(a.p)+'</tr>').join('');
 const batch=data.filter(s=>r.c===s.c&&r.t===s.t).map(calculate).filter(s=>s.choice);
 const hit=batch.filter(s=>ok(s.choice)).length, possible=batch.filter(s=>s.list.some(ok)).length;
 $('batch').textContent='可评价 '+batch.length+' 个，有可行候选 '+possible+' 个，首选成功 '+hit+' 个。有可行候选却没选对 '+(possible-hit)+' 个。';
}
function example(){
 const k=data.findIndex(same),f=$('outcome').value;
 for(let j=1;j<=data.length;j++){
 const r=data[(j+k)%data.length],{list,choice}=calculate(r);
 if(choice&&choice[f]!=='success'&&list.some(a=>a[f]==='success')){
 for(const id of ['c','t','l','g','b'])$(id).value=String(r[id]);
 display();return;
 }}
 $('finding').textContent='此方法与执行时长组合下没有找到这种反例。';
}
const pairData=@@PAIRS@@;
$('pl').innerHTML=$('l').innerHTML;
const strategies=[['只看当前指令',0,true],['只看三步预测修正量',3,false],['三步预测 + 当前指令',3,true],['只看模拟后继修正量',4,false],['模拟后继 + 当前指令',4,true]];
function pickPair(rows,field,prior){
 const cost=r=>Math.fround((field?Math.fround(r[field]):0)+(prior?Math.fround(r[2]):0));
 return rows.reduce((a,b)=>cost(a)<=cost(b)?a:b);
}
function showPair(){
 const sub=pairData.filter(r=>r.c===$('pc').value);
 const index=sub.findIndex(r=>r.b===Number($('pb').value)&&r.l===Number($('pl').value));
 const left=sub[index].b===1;
 $('litTitle').textContent='亮灯 · '+(left?'左':'右')+'门';
 $('darkTitle').textContent='关灯 · '+(left?'右':'左')+'门';
 const cell=r=>'<td>'+((r[0]-4)*.45).toFixed(2)+'　<span class="'+(r[1]==='success'?'ok':'bad')+'">'+labels[r[1]]+'</span></td>';
 $('pairs').innerHTML=strategies.map(([label,field,prior])=>{
 const res=sub.map(r=>[pickPair(r.lit,field,prior),pickPair(r.dark,field,prior)]);
 const success=p=>p.every(a=>a[1]==='success');
 const pair=res[index],pass=success(pair);
 return '<tr><td>'+label+'</td>'+pair.map(cell).join('')+'<td class="'+(pass?'ok':'bad')+'">'+(pass?'通过':'未通过')+'</td><td>'+res.filter(success).length+' / '+sub.length+'</td></tr>';
 }).join('');
}
$('nextPair').onclick=()=>{
 const i=(Number($('pl').value)*2+Number($('pb').value)+1)%96;
 $('pl').value=String(Math.floor(i/2));$('pb').value=String(i%2);showPair();saveView();
};
$('example').onclick=()=>{example();saveView()};
const controls=[...document.querySelectorAll('select')];
const online=['http:','https:'].includes(location.protocol);
const hint=online?'链接会记录两个实验的设置。':'离线复现码不含本机路径。在另一份相同版本的页面粘贴即可还原两个实验。';
if(online)$('copyView').textContent='复制样例链接';
function viewHash(){
 const params=new URLSearchParams({rf:'1'});
 for(const s of controls)params.set(s.id,s.value);
 return '#'+params.toString();
}
function saveView(){
 const hash=viewHash();
 $('viewCode').value='';
 $('shareStatus').textContent=hint;
 if(location.hash===hash)return;
 try{history.replaceState(history.state,'',hash)}
 catch{location.hash=hash}
}
function restoreView(hash){
 const params=new URLSearchParams(hash.slice(1));
 // Validate the entire selection before changing either independent experiment.
 if(!hash.startsWith('#rf=1&')||params.getAll('rf').length!==1||!controls.every(s=>
   params.getAll(s.id).length===1&&[...s.options].some(o=>o.value===params.get(s.id))))return false;
 for(const s of controls)s.value=params.get(s.id);
 showPair();display();
 return true;
}
function openView(){
 $('viewCode').value='';
 $('shareStatus').textContent=hint;
 if(restoreView(location.hash))return;
 // Keep the original counterexample for bare URLs and legacy anchors.
 for(const s of controls)s.selectedIndex=0;
 showPair();example();
 if(location.hash.startsWith('#rf='))$('shareStatus').textContent='复现码不完整或版本不匹配，已显示默认样例。';
}
for(const s of controls)s.onchange=()=>{
 if(s.closest('#pairPanel'))showPair();else display();
 saveView();
};
$('loadView').onclick=()=>{
 const code=$('viewCode').value.trim();
 const start=code.indexOf('#');
 if(start===-1||!restoreView(code.slice(start))){
   $('shareStatus').textContent='无法识别复现码，原设置未变。请检查是否复制完整。';
   return;
 }
 saveView();
 $('shareStatus').textContent='已还原换口令实验和主实验的设置。';
};
$('viewCode').onkeydown=e=>{if(e.key==='Enter')$('loadView').click()};
$('copyView').onclick=async()=>{
 const hash=viewHash();
 const value=online?location.origin+location.pathname+hash:hash;
 try{
   await navigator.clipboard.writeText(value);
   if(viewHash()===hash)$('shareStatus').textContent=online?'已复制样例链接。':'已复制复现码。请在另一份相同版本的页面中粘贴。';
 }catch{
   if(viewHash()!==hash)return;
   $('viewCode').value=value;
   $('viewCode').focus();
   $('viewCode').select();
   $('shareStatus').textContent='浏览器未允许自动复制，请手动复制选中的文字。';
 }
};
window.addEventListener('hashchange',openView);
openView();
</script></html>
