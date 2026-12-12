"""A local, offline explorer of the paired measurements and per-request budgets."""

import json
from common import HERE, OUT, read_csv

template="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>ForgeKernel · H200 研究笔记</title>
<style>
body{margin:0;background:#f4f5f1;color:#142e33;font:16px/1.65 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1000px;margin:auto;padding:36px 5%}header{border-top:6px solid #006b63;padding-top:18px}
h1{font-size:clamp(25px,4vw,42px);line-height:1.25;margin:12px 0 8px;letter-spacing:-1px}
h2{font-size:22px;margin:0 0 10px}section{margin:24px 0;background:#fff;border:1px solid #d8e2df;padding:24px;border-radius:15px}
small,p{color:#455e62}p{margin:10px 0}b{color:#006b63}
nav{display:flex;gap:12px;flex-wrap:wrap;margin:16px 0 28px}label{font-size:13px;color:#365557}
select{display:block;font:inherit;font-weight:600;color:#163e42;padding:7px 16px 7px 8px;border:1px solid #aecac6;border-radius:7px;background:white}
.row{display:grid;grid-template-columns:minmax(150px,31%) 1fr 87px 68px;gap:10px;align-items:center;margin:9px 0;font-size:14px}
.row>span:last-child,.row>strong{text-align:right}.bar{height:19px;background:#edf3f0;border-radius:3px}.bar i{display:block;height:100%;border-radius:3px}
.neg{color:#99471d}.pos{color:#006b63}table{border-collapse:collapse;min-width:610px;width:100%;font-size:14px}
td,th{padding:7px 10px;text-align:right;border-top:1px solid #e3e9e8}td:first-child,th:first-child{text-align:left}th{background:#edf3f0}
@media(max-width:600px){.row{grid-template-columns:minmax(105px,36%) 1fr 62px 53px;font-size:12px;gap:5px}section{padding:13px}main{padding:20px 3%}}
</style><main><header><b>FORGEKERNEL　 /　 H200　 /　 01</b>
<h1>平台期里，哪一步真正改变了性能？</h1>
<p>同一轮内比较三个形状和三组新输入。延迟越短越好，倍率大于 1 表示优于该组参照。</p></header>
<section><h2>01　拆开一次突破</h2>
<nav><label>实验<select id="view"></select></label>
<label>测量窗口<select id="shape"><option value="0">三形状几何均值</option><option>8</option><option>128</option><option>1024</option></select></label>
<label>输入种子<select id="seed"></select></label></nav>
<div class="row"><span>候选</span><span>设备时延</span><strong>μs</strong><span>倍率</span></div>
<div id="chart" aria-live="polite"></div><p id="note"></p>
<small>每个形状和种子先取 11 次计时的中位数，每次测 32 次调用。完整入口含宿主分派影响，不能直接与 Graph 的数字相减。图中均为通过本批数值检查的实现。</small>
</section>
<section><h2>02　从提案到真机收益</h2>
<p>各行以实际请求为分母。每次只生成一份补丁，未输出、编译失败和精度失败均保留。</p>
<div style="overflow:auto"><table><thead><tr><th>预算与方向</th><th>请求</th><th>撞上限</th><th>新映像</th><th>上卡</th><th>全通过</th><th>快于父本¹</th><th>均输出</th></tr></thead><tbody id="budget"></tbody></table></div>
<small>¹ 父本时延除以候选时延大于 1.015。破折号表示未测。关闭推理的样本只做了离线评分。相邻检查点并非独立任务。各条件的 GPU 入选规则见研究报告。</small></section>
<p>ForgeKernel · 研究分支 research/plateau-evidence　|　数据来自 results/measurements.csv 与 results/budget.csv</p>
</main><script>
const [data,budgets]=__DATA__;
const scenes=[
['完整入口 · 提前一轮','eager2','d40',[['d40','此前最佳 · i18'],['d42','当前树 · i19'],['d42_u3','i19 + 一行展开'],['d44','历史突破 · i21'],['d102','远期版本 · 归档 102']],'i19 单行改动接近历史 i21。归档 102 只供远期对照，未进入实验模型的输入。'],
['Graph · 正反消融','confirm','d42',[['d42','原版 · i19'],['d42_u2','展开 2 次'],['d42_u3','展开 3 次'],['d44','历史突破 · i21'],['d44_u1','i21 禁用展开']],'先在旧实现上增加展开，再把新实现的展开关掉。两个方向都支持这次提速主要来自展开。'],
['Graph · 一次独立提案','replication','d44',[['d43','当轮起点 · i20'],['d44','历史突破 · i21'],['d43_u3','仅展开'],['long_down-21-retire-0','仅前缀和 A'],['d43_u3_scan','展开 + 前缀和 A'],['repeat_down-21-retire-0','仅前缀和 B'],['d43_u3_rep','展开 + 前缀和 B']],'A 和 B 来自两次独立采样。比较 M=8 和 M=1024，可见前缀和的主要收益集中在小形状。'],
['Graph · i38 改变方向','replication','d56',[['d45','更早同映像 · i22'],['d56','起点 · i37'],['repeat_down-38-scope-0','保留原段 · i38'],['repeat_down-38-retire-0','段外提案 · i38'],['d58','历史 · i40']],'i22 和 i37 的离线设备映像相同。单次段外提案有效，同一条件的另一次采样没有取得提速。'],
['Graph · 负迁移','confirm','d40',[['d40','早期版本 · i18'],['d40_u2','早期展开 2 次'],['d40_u3','早期展开 3 次'],['d42','下一版 · i19'],['d42_u3','下一版展开 3 次']],'同一编译动作在相邻版本上发生方向翻转。查看 M=1024 会看到早期版本在这一个形状也有提速。']
];
const get=id=>document.getElementById(id), view=get('view'), shape=get('shape'), seed=get('seed');
function render(){
 const [title,key,ref,candidates,note]=scenes[+view.value];
 const rows=data.filter(x=>x[0]===key&&(!+seed.value||+seed.value===x[2])&&(!+shape.value||+shape.value===x[3]));
 function cost(n){const a=rows.filter(x=>x[1]===n).map(x=>x[4]);return Math.exp(a.reduce((x,y)=>x+Math.log(y),0)/a.length)}
 const base=cost(ref), max=Math.max(...candidates.map(x=>cost(x[0])));
 get('chart').innerHTML=candidates.map(([n,label])=>{
  const val=cost(n), speed=base/val, color=n===ref?'#5f7284':speed>1.015?'#007e70':speed<.985?'#bb6335':'#9cb2b4';
  return '<div class="row" title="'+n+'"><span>'+label+'</span><div class="bar"><i style="background:'+color+';width:'+(100*val/max)+'%"></i></div><strong>'+val.toFixed(2)+'</strong><span class="'+(speed>1?'pos':'neg')+'">'+(n===ref?'参照':speed.toFixed(3)+'×')+'</span></div>'
 }).join('');
 get('note').textContent=note;
}
function scene(){let k=scenes[+view.value][1];seed.innerHTML='<option value="0">全部</option>'+[...new Set(data.filter(x=>x[0]===k).map(x=>x[2]))].map(x=>'<option>'+x+'</option>').join('');render()}
view.innerHTML=scenes.map((s,i)=>'<option value="'+i+'">'+s[0]+'</option>').join('');
view.onchange=scene;shape.onchange=seed.onchange=render;scene();
const m={live:'短预算',off:'关闭推理',long:'长预算',repeat:'长预算复采',scope:'范围消融'},a={standing:'原指令',retire:'退役',scope:'退役保范围',inner:'段内',side:'段外'};
get('budget').innerHTML=budgets.map(b=>'<tr>'+[m[b.mode]+' · '+a[b.arm],b.n,b.max_tokens,b.novel,b.tested,+b.tested?b.passed:'—',+b.tested?b.parent_gain_gt_1p5:'—',Math.round(b.tokens/b.n).toLocaleString('en-US')].map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('');
</script></html>"""

if __name__ == "__main__":
    points=[[r['label'],r['name'],int(r['seed']),int(r['m']),float(r['us'])]
            for r in read_csv(OUT/'measurements.csv') if r['us']]
    (HERE/'explore.html').write_text(template.replace('__DATA__',json.dumps([points,read_csv(OUT/'budget.csv')])))
