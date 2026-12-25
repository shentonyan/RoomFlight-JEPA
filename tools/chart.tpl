<div class="plot" id="plot">
<small>交互实验　/　只读种子 11 · 每格 128 个布局</small>
<h3>预测跨度越长，复制还有优势吗？</h3>
<div class="inputs">
<label>曝光 <select id="exposure"><option value="normal">普通</option><option value="dim">调暗至 0.62 倍</option></select></label>
<label>横移速度 <select id="speed"><option value="0.5">0.50 m/s</option><option value="1.25" selected>1.25 m/s</option><option value="1.8">1.80 m/s</option></select></label>
</div>
<div id="bars"></div>
<p id="explain" aria-live="polite"></p>
<small>条长为同一特征空间下的均方误差，越短越好。每次选择共享同一横轴，切换条件后更新刻度。数据来自随本报告附带的 <a href="../studies/forecast/results.json">results.json</a>。</small>
</div>
