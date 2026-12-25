<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>@@TITLE@@ · RoomFlight</title>
<style>
:root{color-scheme:light;--ink:#142f39;--teal:#006c69;--teal2:#11847e;--blue:#476899;--paper:#fff;--mist:#f3f7f6;--line:#d9e3e2;--muted:#48636a;--clay:#a84722;scroll-padding-top:24px}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.85 'Segoe UI','Microsoft YaHei',system-ui,sans-serif;overflow-wrap:anywhere}a{color:var(--teal);text-underline-offset:.22em;text-decoration-thickness:1px}a:hover{color:var(--clay)}
.wrap{max-width:1400px;margin:auto;display:grid;grid-template-columns:277px minmax(0,1fr)}
aside{height:100vh;position:sticky;top:0;overflow:auto;border-right:1px solid var(--line);padding:36px 18px 16px 22px;background:var(--mist)}
.brand{display:flex;align-items:center;gap:9px;letter-spacing:.05em;color:var(--ink);font-weight:700;text-decoration:none}
.brand svg{width:32px;height:32px;flex:none}
nav{display:grid;gap:5px;margin:26px 0}nav a{display:flex;align-items:baseline;gap:10px;border-radius:6px;font-size:14px;line-height:1.55;padding:9px 10px;text-decoration:none;color:var(--muted)}
nav b{flex:0 0 18px;white-space:nowrap;font:600 12px/1.6 Consolas,monospace;color:var(--teal)}
nav a.active{background:#dceee9;color:#005754;font-weight:600}
nav a:hover{background:#e3edeb}
small{font-size:13px;color:var(--muted);line-height:1.6}
main{min-width:0;padding:46px clamp(24px,5vw,82px) 100px;max-width:1120px}
header{padding:24px 0 32px}
header small,.plot>small:first-child{font-weight:600;letter-spacing:.06em;color:var(--teal)}
h1,h2,h3,h4{line-height:1.4;letter-spacing:-.012em;text-wrap:pretty}
h1{font-size:clamp(31px,3.85vw,53px);margin:14px 0 20px;letter-spacing:-.04em}
header p{font-size:18px;max-width:42em;line-height:1.75;color:var(--muted)}
.chips{margin:25px 0 0;display:flex;gap:12px;flex-wrap:wrap}
.chips a{font-size:14px;text-decoration:none;display:inline-flex;align-items:center;padding:8px 14px;background:var(--teal);color:white;border:1px solid var(--teal);border-radius:5px}
.chips a:nth-child(n+2){background:var(--paper);color:var(--teal)}
section{padding:23px 0 35px;border-top:1px solid var(--line);scroll-margin-top:8px}
h2{font-size:clamp(23px,2.2vw,32px);margin:12px 0 22px}h3{font-size:21px;margin:38px 0 15px}h4{font-size:17px;margin:25px 0 10px}
li{margin:.3em 0}ul,ol{padding-left:1.5em}blockquote{margin:1em 0;background:var(--mist);border-left:4px solid var(--teal2);padding:4px 18px}
.table{overflow-x:auto;margin:1.45em 0;border:1px solid var(--line);border-radius:7px}
table{font-size:14px;width:100%;border-collapse:collapse;line-height:1.65;font-variant-numeric:tabular-nums}
th,td{text-align:left;vertical-align:top;min-width:5.2em;padding:11px 13px;border-bottom:1px solid var(--line)}
th{background:#e7f2ef;color:#134947}tr:last-child td{border-bottom:none}tr:nth-child(2n){background:#fafcfb}td>p:first-child{margin-top:0}
code,pre{font:14px/1.7 Consolas,monospace}code{padding:2px 4px;background:#edf4f3;border-radius:4px}pre{color:#e4f3ed;background:#142f39;border-radius:7px;overflow:auto;padding:17px 20px}pre code{background:none;padding:0}
math{font-family:'Cambria Math','STIX Two Math',math;font-size:1.09em;max-width:100%}.formula{max-width:100%;overflow-x:auto;margin:1em 0;padding:9px 0}.formula math{display:block math;margin:auto;width:max-content;max-width:none}math[display="inline"]{overflow-x:auto;overflow-y:hidden;vertical-align:middle}
.plot{background:#f2f7f6;border:1px solid var(--line);padding:20px 22px;border-radius:10px;margin:30px 0}.plot h3{margin:8px 0 16px}
.inputs{display:flex;gap:12px 24px;align-items:center;flex-wrap:wrap}
input,select{max-width:100%;font:inherit;font-size:15px;padding:6px 9px;border:1px solid #91aead;border-radius:5px;background:#fff;color:var(--ink)}label{font-size:14px}
#bars{font-size:14px;font-variant-numeric:tabular-nums}.group{border-top:1px solid #d3e1dd;margin-top:15px;padding-top:10px}.bar{display:grid;grid-template-columns:75px 1fr 58px;align-items:center;gap:7px}.bar i{height:11px;background:var(--teal2);border-radius:2px}.bar:last-child i{background:var(--blue)}
.bar span:last-child{text-align:right}#explain{font-size:15px}
#refs ul{list-style:none;padding:0}#refs li{border-bottom:1px solid var(--line);padding:9px 0;font-size:14px}#refs small{display:block}#q{width:min(100%,450px)}
#progress{position:fixed;top:0;left:0;height:3px;background:#149681;z-index:3}
@media(max-width:880px){.wrap{display:block}aside{position:relative;border-right:none;border-bottom:1px solid var(--line);height:auto;padding:16px 20px}aside>small{display:none}nav{display:flex;gap:6px;overflow:auto;margin:12px 0 0}nav a{flex:none;max-width:255px;background:#e5eeeb}nav a span{text-overflow:ellipsis;overflow:hidden;white-space:nowrap}main{padding:8px 20px 70px}header p{font-size:16px}.plot{padding:14px}table{min-width:540px}section{padding:14px 0 23px}}
@media print{#progress,aside,.chips,#q{display:none}.wrap,main{display:block;margin:0;padding:0;max-width:none}body{font:10pt/1.6 'Microsoft YaHei',sans-serif}section{break-before:page}#c00{break-before:auto}pre{white-space:pre-wrap;color:var(--ink);background:var(--mist);font-size:8pt}tr,.plot,.group,math[display="block"]{break-inside:avoid}table{font-size:8pt}th,td{padding:5px;min-width:0}.table{overflow:visible}h2,h3,h4{break-after:avoid}}
</style>
</head>
<body><div id="progress"></div>
<div class="wrap">
<aside>
<a href="#top" class="brand"><svg viewBox="0 0 40 40" aria-hidden="true"><rect x="1" y="1" width="38" height="38" rx="9" fill="#006c69"/><path d="M9 31V10h21v21M16 30V17h8v13M6 26l14 7 14-7" stroke="#d9f3e5" fill="none" stroke-width="2"/></svg>RoomFlight · JEPA</a>
<nav>@@NAV@@
<a href="#refs"><b>＋</b><span>检索全部来源</span></a></nav>
<small>正文、公式与交互图可离线阅读。<br>外部论文及代码链接需要联网。<br>仓库内链接以 docs 目录为起点。</small>
</aside>
<main id="top">
<header><small>研究与复现　 /　2026.12.25</small>
<h1>@@TITLE@@</h1>
<p>预测未来的画面特征，能让无人机飞得更好吗？从图像遮挡、特征塌缩和动作规划，读到双门飞行的配对实验。</p>
<div class="chips"><a href="#c06">看 RoomFlight 实验</a><a href="#plot">交互比较预测误差</a><a href="#refs">查阅 @@COUNT@@ 个来源链接</a></div></header>
@@CONTENT@@
<section id="refs"><h2>检索资料与源码</h2>
<p>按网址去重，同一论文的不同版本、定位页和源代码会分别列出。数量不代表独立论文数。每条左上角的编号指向引用章节。可按论文题名、作者、网站或小节检索。仓库另附 <a href="references.bib">57 条 BibTeX 记录</a>。</p>
<input id="q" type="search" placeholder="输入模型、作者、篇名或网站" aria-label="检索来源">　<small id="found" aria-live="polite"></small>
<ul>@@LINKS@@</ul></section>
<a href="#top">返回开头 ↑</a>
</main></div>
<script>
const data=@@FORECAST@@;
const el=id=>document.getElementById(id);
function plot(){
 const rows=data.cells.filter(r=>r.exposure===el('exposure').value&&r.speed===Number(el('speed').value));
 const high=Math.max(...rows.flatMap(r=>[r.copy,r.matched]));
 el('bars').innerHTML=rows.map(r=>'<div class="group"><strong>'+(r.steps*.4).toFixed(1)+' 秒</strong>　误差比复制'+(r.skill>0?'低 ':'高 ')+Math.abs(r.skill*100).toFixed(1)+'%'+[['动作预测',r.matched],['复制当前',r.copy]].map(([n,v])=>'<div class="bar"><span>'+n+'</span><i style="width:'+(100*v/high)+'%"></i><span>'+v.toFixed(4)+'</span></div>').join('')+'</div>').join('');
 el('explain').textContent='低于复制基线的时间点共 '+rows.filter(r=>r.skill>0).length+' 个。按布局逐对比较，三个时点分别有 '+rows.map(r=>r.beats_copy).join('、')+' 个布局预测更准（每个时点共 128 个）。';
}
el('speed').onchange=el('exposure').onchange=plot;plot();
const entries=[...document.querySelectorAll('#refs li')];
function filter(){
 const k=el('q').value.toLowerCase().trim();let n=0;
 for(const li of entries){li.hidden=!(li.textContent+' '+li.querySelector('a').href).toLowerCase().includes(k);if(!li.hidden)n++}
 el('found').textContent=n+' / '+entries.length+' 个地址';
}
el('q').oninput=filter;filter();
const sections=[...document.querySelectorAll('main>section')],nav=[...document.querySelectorAll('nav a')];
function mark(){
 let curr=0;sections.forEach((s,i)=>{if(s.getBoundingClientRect().top<155)curr=i});
 nav.forEach((a,i)=>a.classList.toggle('active',curr===i));
 el('progress').style.width=(100*scrollY/Math.max(1,document.documentElement.scrollHeight-innerHeight))+'%';
}
addEventListener('scroll',mark,{passive:true});mark();
</script></body></html>
