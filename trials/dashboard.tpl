<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>四个方向的飞行实验 · RoomFlight</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f6f5;color:#18323e;font:16px/1.7 system-ui,'Microsoft YaHei',sans-serif}main{width:min(1060px,94%);margin:44px auto 80px}
h1,h2,h3{line-height:1.4;margin:.45em 0}h1{font-size:clamp(28px,4vw,44px);letter-spacing:-.05em}h2{font-size:23px}p{margin:12px 0;color:#3d5660}
a{color:#006860;text-underline-offset:.23em}header{margin:0 0 28px}header small,.num{color:#04685d;font-weight:700;letter-spacing:.08em}
nav{display:flex;flex-wrap:wrap;gap:10px;margin:18px 0}nav a{font-size:14px;background:#05695d;color:white;text-decoration:none;padding:9px 15px;border-radius:6px}
section{border:1px solid #dce4e4;background:white;border-radius:12px;padding:clamp(15px,3.4vw,32px);margin:18px 0}strong{color:#122f33}
.controls{display:flex;align-items:center;flex-wrap:wrap;gap:8px 15px;margin:18px 0}label,small{font-size:14px;color:#3d5660}select{font:inherit;color:#123f44;background:#f6faf9;padding:8px;border:1px solid #abc7c4;border-radius:4px;max-width:100%}
.scroll{overflow:auto;margin:16px 0}table{font-size:14px;line-height:1.6;border-collapse:collapse;width:100%;min-width:650px;white-space:nowrap;font-variant-numeric:tabular-nums}
th,td{padding:12px 10px;text-align:right;border-bottom:1px solid #e1e8e7}th:first-child,td:first-child{text-align:left}th{background:#f2f7f6;color:#405a62}
.bar{display:flex;align-items:center;gap:9px;justify-content:flex-end}.bar span{width:100px;height:10px;background:#e9efef;border-radius:3px;overflow:hidden}.bar i{height:100%;display:block;background:#128276}.bar b{min-width:38px}
.plus{color:#00685a}.minus{color:#a74228}.note{background:#eef5f4;padding:12px 16px;border-left:4px solid #0a8070;border-radius:3px}
@media(max-width:600px){main{margin-top:23px}h2{font-size:20px}p{font-size:15px}nav a{padding:7px 10px}label{display:block}select{display:block}th,td{padding:10px 7px}}
</style>
<main>
<header><small>ROOMFLIGHT　 /　2026.12.25　/　离线数据</small>
<h1>哪种改进能让无人机穿过门？</h1>
<p>12,096 次新增双门仿真，2,304 组未来特征配对，68 条测试指令。三个计数各自独立。选择场景后可检查成功、碰撞和新引入的失败。</p>
<nav><a href="recovery.html">丢帧恢复对照 ↗</a><a href="command.html">两段任务回放 ↗</a><a href="#language">指令测试 ↓</a><a href="https://github.com/shentonyan/RoomFlight-JEPA/tree/main/trials">代码与方法 ↗</a></nav></header>
<section>
<small class="num">01　闭环飞行</small>
<h2>比较在线规划与短时记忆</h2>
<div class="controls"><label>测试条件　<select id="scene">
<option value="mixed">暗光窄门＋两次丢帧</option><option value="clean">普通房间</option><option value="shift">暗光窄门</option><option value="burst">两次丢帧</option><option value="long">连续丢帧 3 秒</option><option value="jitter">随机两次丢帧＋速度噪声</option><option value="late">接近门时长丢帧＋速度噪声</option>
</select></label><label>视觉策略　<select id="visual"><option value="jepa">JEPA 组</option><option value="bc">行为克隆 BC</option></select></label></div>
<div class="scroll"><table><thead><tr><th>方法</th><th>成功 / 192</th><th>碰撞</th><th>错门</th><th>超时</th><th>救回 / 新增失败</th><th>成功率差</th></tr></thead><tbody id="flight"></tbody></table></div>
<p id="result" class="note" aria-live="polite"></p>
<small>每格为 48 个布局的四种灯光和意图组合。只显示拟定条件下运行过的方法。成功率差与同视觉策略的无记忆直接控制配对，单位为百分点。BC 是更强的另一个视觉基线。</small>
</section>
<section>
<small class="num">02　追加复核</small>
<h2>换成 64 个新布局，速度推算还有效吗？</h2>
<p>共 3,072 次飞行。遮挡起止、图像增益与速度测量误差在两种控制之间完全配对。下列三个数字依次对应训练种子 11、22、33，每个种子 256 次。</p>
<div class="scroll"><table><thead><tr><th>视觉策略</th><th>直接控制成功数</th><th>速度推算成功数</th><th>救回 / 新增失败</th><th>变化与探索性 95% 区间（百分点）</th></tr></thead><tbody id="confirm"></tbody></table></div>
<small>布局和训练种子按组重采样。若区间跨过零，就仍然无法排除没有净收益。已知哪些帧丢失，目标门位置固定。</small>
</section>
<section>
<small class="num">03　多步预测</small>
<h2>换成三步训练，在哪个时点开始受益？</h2>
<div class="scroll"><table><thead><tr><th>未来时刻</th><th>复制当前</th><th>原预测头</th><th>另训单步</th><th>另训三步</th><th>三步相对单步误差</th></tr></thead><tbody id="fore"></tbody></table></div>
<p>每种方法使用同一个冻结的视觉编码器。数字为特征均方误差，越小越好。每个时点 768 对，来自 128 个布局、两种曝光和三种横移速度。这是开环预测，与过门成功率分开判断。</p>
</section>
<section id="language">
<small class="num">04　视觉语言接口</small>
<h2>能听懂多少种表达，会不会错误执行？</h2>
<div class="controls"><label>统计样本　<select id="subset"><option value="language_unseen">排除训练重合，63 条</option><option value="language">所有测试，68 条</option></select></label></div>
<div class="scroll"><table><thead><tr><th>方法</th><th>有效命中</th><th>其中两段命中</th><th>有效但错接</th><th>应拒却接收</th><th>接入 BC 暗光窄门</th></tr></thead><tbody id="lang"></tbody></table></div>
<p>最后一列是语言输出与已完成的飞行记录组合后的任务完成率。要求完整意图正确，且每段都飞行成功。两段任务独立重置。此处没有追加飞行次数。语音来自同一种合成音色。</p>
</section>
<section><small class="num">05　单帧成本</small><h2>收到一张图时的 CPU 决策时间</h2>
<div class="scroll"><table><thead><tr><th>策略</th><th>中位数（毫秒）</th><th>第 95 百分位（毫秒）</th></tr></thead><tbody id="timing"></tbody></table></div>
<small>单个样本、3 个 CPU 线程，预热 30 次再交错测 300 次。含编码器和动作选择，不计语音、传感器、渲染和物理仿真。未模拟真实端到端延迟。</small></section>
<footer><small>RoomFlight 独立仿真 · 所有成绩限于本项目的合成场景 · <a href="summary.json">实验汇总</a>　<a href="confirmation.json">复核数据</a></small></footer></main>
<script>
const d=@@PAYLOAD@@;
const $=id=>document.getElementById(id);
const names={direct:'直接控制',hold:'保持上一指令',track:'速度推算',gru:'GRU 记忆',analytic:'解析规划',original:'原预测头规划',one:'单步训练后规划',three:'三步训练后规划'};
const methods={text_exact:'原两句 · 文字',text_rule:'扩展规则 · 文字',text_net:'字符 GRU · 文字',tts_exact:'原两句 · 语音',tts_rule:'扩展规则 · 语音'};
const row=a=>'<tr>'+a.map(x=>'<td>'+x+'</td>').join('')+'</tr>';
const num=(n,reverse=false)=>'<strong class="'+(n===0?'':(reverse?-n:n)>0?'plus':'minus')+'">'+(n>0?'+':'')+n.toFixed(2)+'</strong>';
function show(){
 const c=$('scene').value,v=$('visual').value;
 const subset=d.cells.filter(r=>r.scene===c&&r.visual===v).sort((a,b)=>Object.keys(names).indexOf(a.method)-Object.keys(names).indexOf(b.method));
 $('flight').innerHTML=subset.map(r=>row([names[r.method],'<div class="bar"><span><i style="width:'+100*r.success/r.n+'%"></i></span><b>'+r.success+'</b></div>',r.collision,r.wrong,r.timeout,r.gained+' / '+r.lost,num(r.delta_pp)])).join('');
 const b=d.cells.find(r=>r.scene===c&&r.visual!==v&&r.method==='direct');
 $('result').textContent=(v==='bc'?'BC':'JEPA 组')+' 直接控制成功 '+subset[0].success+' 次，同场景下'+(v==='bc'?' JEPA 组':' BC')+' 直接控制成功 '+b.success+' 次。'+(subset.length===1?'此组合只运行了直接控制。':'差值为零时也应检查两侧是否各有得失。');
}
function language(){
 const source=d[$('subset').value];
 $('lang').innerHTML=Object.entries(methods).map(([k,name])=>{const r=source[k],j=r.joint.shift_bc;return row([name,r.matched+' / '+r.valid,r.hits_two+' / '+r.n_two,r.wrong_valid,r.false_accept+' / '+r.invalid,(100*j.complete/j.possible).toFixed(1)+'%'])}).join('');
}
$('confirm').innerHTML=Object.entries(d.confirm).map(([k,r])=>row([k.toUpperCase(),r.direct.join(' / '),r.track.join(' / '),r.gained+' / '+r.lost,num(r.delta_pp)+'　['+r.ci95_pp.join(', ')+']'])).join('');
$('fore').innerHTML=d.forecast.map(r=>row([r.seconds+' 秒', ...['copy','original','one','three'].map(k=>r[k].toFixed(4)),num(-r.relative_reduction_pct,true)+'%'])).join('');
$('timing').innerHTML=Object.entries(d.timing).map(([k,t])=>row([names[k],t.median_ms,t.p95_ms])).join('');
$('scene').onchange=$('visual').onchange=show;$('subset').onchange=language;show();language();
</script></html>
