"""Build standalone V3 reports from the saved experiment runs."""
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1] / "artifacts"


def read(name):
    return json.loads((ROOT / f"v3_{name}.json").read_text(encoding="utf-8"))


def dataset():
    runs = read("vs_v2_benchmark")
    full = read("core_benchmark")["v3"]
    ablation = read("ablation_report")["results"]
    pruned = read("pruned_comparison")["results"]
    markets = [r["scenario"] for r in full["scenarios"]]
    if len(markets) != 6 or len(ablation) != 12 or len(pruned) != 3:
        raise ValueError("Unexpected experiment dimensions")
    for i, run in enumerate(pruned, 1):
        if not run["variant"].startswith(f"P{i}_") or markets != [s["scenario"] for s in run["scenarios"]]:
            raise ValueError("Pruning experiment order changed")
    for i, run in enumerate(ablation):
        if not run["variant"].startswith(f"{i:02}_"):
            raise ValueError("Ablation order changed")
    models = [full, *pruned]
    for prefix in ("bh_", "rule_"):
        rows = [{k[len(prefix):]: v for k, v in s.items() if k.startswith(prefix)}
                for s in full["scenarios"]]
        models.append(dict(scenarios=rows, **{
            "mean_" + k: mean(s[k] for s in rows) for k in rows[0]
        }))
    return dict(a=ablation, models=models, old=runs["v2"], paired=runs["v3"])


STYLE = """
*{box-sizing:border-box}
body{margin:0;color:var(--foreground,#17273e);font:14px/1.6 var(--font-sans,system-ui,"Microsoft YaHei",sans-serif)}
main{margin:auto;max-width:728px}
h1,h2,p{margin:0}h2{font-size:17px;letter-spacing:.01em;margin:16px 0 3px}
p,small,footer{color:var(--muted-foreground,#64748b);font-size:12px}
strong,td,svg{font-family:var(--font-mono,Consolas,monospace);font-variant-numeric:tabular-nums}
.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin:8px 0}
.grid div,button{border:1px solid var(--border,#dbe3ee);background:var(--card,#fff);border-radius:var(--radius,9px);padding:8px}
strong{display:block;font-size:clamp(16px,3.3vw,26px);line-height:1.35}
button{font:inherit;color:inherit;padding:5px 10px;cursor:pointer}
button:hover,button:focus-visible{border-color:var(--primary,#2563eb)}
button[aria-pressed=true]{background:var(--primary,#245bce);color:var(--primary-foreground,white)}
nav,.legend{display:flex;gap:6px;flex-wrap:wrap;font-size:12px;margin:9px 0}
.legend{gap:12px}.legend i{display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:4px}
svg{width:100%;display:block;font-size:12px;fill:currentColor}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:12px;white-space:nowrap}
td,th{border-bottom:1px solid var(--border,#dbe3ee);text-align:right;padding:6px}
th:first-child,td:first-child,td.note{text-align:left}
td.note{white-space:normal;min-width:230px;font-family:inherit}
.focus{background:color-mix(in srgb,var(--primary,#2563eb) 8%, transparent)}
.pos{color:var(--success,#047857)}.neg{color:var(--destructive,#be3947)}
@media(max-width:540px){.grid{grid-template-columns:1fr 1fr}td,th{padding:4px}}
"""
LONG = """
body{background:#f4f7fb}main{max-width:1120px;padding:32px 16px}
header{background:linear-gradient(115deg,#101f39,#173f68);border-radius:16px;padding:32px;color:white}
header p{color:#c3d9ef;font-size:14px;max-width:760px}
header small{color:#80e2d3;letter-spacing:.12em}h1{font-size:clamp(24px,4vw,38px);margin:12px 0}
section,.grid div{background:white;border:1px solid #dfe7f1;border-radius:14px;padding:20px}
section{margin:18px 0}h2{font-size:21px;margin:0 0 6px}p,td,th,nav{font-size:14px}
.grid{margin:16px 0;gap:12px}strong{font-size:30px}td,th{padding:10px 8px}
.flow{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:16px 0}
.flow div{border-top:3px solid #0d9488;background:#effaf8;padding:12px}
.flow button{display:block;width:100%;margin-top:7px;font-size:13px}
.flow .cut{border-style:dashed;color:#a44326;background:#fff6ee}
.flow button[aria-pressed=true]{color:white;background:#235bcb}
#detail{background:#edf4ff;padding:14px;color:#204775;border-radius:8px}
@media(max-width:700px){.flow{grid-template-columns:1fr 1fr}section,header,.grid div{padding:12px}main{padding:10px}}
"""
HERO = """
<header><small>FINANCETRANSFORM　 /　 V3 研究报告　　 ✓ 102 项测试通过</small>
<h1>从 V2 到 V3 Full，再到 P2 UltraLite</h1>
<p id="intro"></p></header>
"""
PIPE = """
<section><h2>01　P2 如何精简模型</h2>
<p>沿处理顺序选择模块，查看四场景消融证据。实线表示保留，虚线表示移除或缩减。</p>
<div class="flow" id="flow"></div><p id="detail" aria-live="polite"></p></section>
"""
END = """
<section><h2>04　剪枝决策与证据</h2>
<p>Δ 夏普为变体减去同组完整模型。每行只反映该开关组合在本次运行中的变化，不能把各行增益相加。</p>
<div class="scroll" id="decisions"></div></section>
<section><h2>05　跨版本复核</h2><p>下表使用同一份九场景基准。六场景实验另行运行，不能将两组均值之差全部归因于剪枝。</p>
<div class="scroll" id="paired"></div></section>
<footer>数据来源　v3_vs_v2_benchmark.json · v3_core_benchmark.json · v3_ablation_report.json · v3_pruned_comparison.json<br>
各指标为场景算术均值。最大回撤按损失幅度展示。耗时为整组实验用时。未报告重复试验置信区间。</footer>
"""
BODY = """
<div id="kpi" class="grid"></div><p id="scope"></p>
@PIPE@
<section><h2>@A@消融实验 · 12 组配置</h2>
<p>BTC 小时线、510300、0700、SPY 日线　/　完整模型与 11 个变体</p>
<nav id="mode"></nav><svg id="ab" height="372" role="img" aria-label="四场景消融对比"></svg>
<p id="caption"></p></section>
<section><h2>@B@六场景策略对比</h2>
<nav id="tabs"></nav><nav id="metric"></nav><div class="legend" id="legend"></div>
<svg id="market" height="244" role="img" aria-label="策略分组对比"></svg>
<p id="context"></p><div class="scroll" id="summary"></div>
<p>— 表示原始记录未提供该指标。买入持有与纯规则基线取自六场景完整模型实验。</p></section>
"""
SCRIPT = """
const {a,models,old,paired}=@DATA@, compact=@COMPACT@;
const $=id=>document.getElementById(id), put=(id,v)=>$(id).innerHTML=v;
const full=models[0],p=models[2],speed=(full.elapsed_s/p.elapsed_s).toFixed(1)+'×';
const fmt=(v,sign=false,pct=false)=>v==null?'—':(sign&&v>0?'+':'')+(v*(pct?100:1)).toFixed(2)+(pct?'%':'');
const sh=v=>fmt(v,true),ret=v=>fmt(v,true,true);
const names=['V3 Full','P1','P2 UltraLite','P3','买入持有','纯规则'];
const markets=['BTC','ETH','510300','0700','SPY','QQQ'];
const colors=['#356aca','#d38c24','#069989','#915cc3','#8594aa','#d35960'].map((v,i)=>i<5?'var(--chart-'+(i+1)+','+v+')':'var(--destructive,'+v+')');
const ids=compact?[2,0,4,5]:[0,1,2,3,4,5];
const labels=['完整模型','去 DiT 降噪','去特征门控','去通道独立分支','去多尺度分解','去变量反转','去差分注意力','仅单次循环','去策略交叉注意力','仅监督学习','仅强化学习','去波动与置信门控'];
const modules=['完整模型','DiT 降噪','特征门控','通道独立分支','多尺度分解','变量反转','差分注意力','多次循环 → 单次','策略交叉注意力','强化学习微调','监督预训练','波动目标与置信门控'];
const notes=['四场景消融参照，独立于六场景基准。','移除后夏普提升最多，耗时也下降，平均收益仍为负。','关闭后换手下降，但夏普恶化，保留特征筛选。','关闭后夏普和回撤均改善。P2 仍保留该分支，值得单独复测。','移除后夏普降低，保留多尺度信号。','关闭后夏普更低，保留变量间建模。','去掉差分机制后夏普转正，换手略降。','单次循环节省时间，夏普改善但仍为负。','移除后耗时和换手均下降，夏普改善。','仅监督训练耗时最短，平均夏普转正。','缺少预训练时换手最高、夏普最低，保留监督训练。','两项同时关闭后夏普改善，无法区分其各自贡献，P2 暂时保留。'];
const cut=[1,6,7,8,9],decision=i=>!i?'参照':i===7?'缩减':cut.includes(i)?'移除':'保留';
const delta=i=>a[i].mean_sharpe-a[0].mean_sharpe;
if(!compact)put('intro','九场景 V2 到六场景 P2，平均夏普 '+sh(old.mean_sharpe)+' → '+sh(p.mean_sharpe)+'，换手 '+fmt(old.mean_turnover)+' → '+fmt(p.mean_turnover)+'。在相同六场景下，P2 相对 V3 Full 提速 '+speed+'。');
put('kpi',[['相对 Full 提速',speed,fmt(full.elapsed_s)+' → '+fmt(p.elapsed_s)+' 秒'],['P2 平均夏普',sh(p.mean_sharpe),'Full　'+sh(full.mean_sharpe)],['P2 平均换手',fmt(p.mean_turnover),'Full　'+fmt(full.mean_turnover)],['P2 平均收益',ret(p.mean_return),'Full　'+ret(full.mean_return)]].map(([k,v,s])=>'<div><small>'+k+'</small><strong>'+v+'</strong><small>'+s+'</small></div>').join(''));
put('scope','六场景均值 · 两者夏普精确到两位小数相同，P2 平均收益更低。P1 去掉降噪、差分注意力和强化学习，P2 再简化循环并移除策略交叉注意力，P3 在 P1 上恢复强化学习。');
function controls(id,items,select,start=0){
 const box=$(id);
 box.innerHTML=items.map(t=>'<button>'+t+'</button>').join('');
 [...box.children].forEach((b,i)=>{b.onclick=()=>{for(const x of box.children)x.setAttribute('aria-pressed',x===b);select(i)}});
 box.children[start].click()
}
function table(id,head,rows,focus){
 put(id,'<table><thead><tr>'+head.map(h=>'<th>'+h+'</th>').join('')+'</tr></thead><tbody>'+rows.map((r,i)=>'<tr class="'+(focus===i?'focus':'')+'">'+r.map((v,j)=>'<td class="'+(id==='decisions'&&j===r.length-1?'note':/^[+]/.test(v)?'pos':/^[-]/.test(v)?'neg':'')+'">'+v+'</td>').join('')+'</tr>').join('')+'</tbody></table>')
}
if(!compact){
 put('flow',[[1,2],[4,3,5],[6,7,8],[10,9,11]].map((g,i)=>'<div>'+['① 输入筛选','② 序列表示','③ 注意力与循环','④ 训练与风控'][i]+g.map(j=>'<button data-i="'+j+'" class="'+(cut.includes(j)?'cut':'')+'">'+modules[j]+'</button>').join('')+'</div>').join(''));
 const buttons=$('flow').querySelectorAll('button');
 for(const b of buttons)b.onclick=()=>{
  for(const x of buttons)x.setAttribute('aria-pressed',b===x);
  const i=+b.dataset.i;
  put('detail',decision(i)+' · '+modules[i]+'　|　消融后 Δ 夏普 '+sh(delta(i))+'　'+fmt(a[i].elapsed_s)+' 秒<br>'+notes[i])
 };
 buttons[0].click();
 table('decisions',['实验','P2 决策','Δ 夏普','收益','换手','耗时 / 秒','解读'],a.map((r,i)=>[labels[i],decision(i),sh(delta(i)),ret(r.mean_return),fmt(r.mean_turnover),fmt(r.elapsed_s),notes[i]]),0);
 table('paired',['模型','平均收益','夏普','最大回撤','换手','耗时 / 秒'],[old,paired].map(r=>[r.variant,ret(r.mean_return),sh(r.mean_sharpe),fmt(r.mean_max_dd,false,true),fmt(r.mean_turnover),fmt(r.elapsed_s)]))
}
const txt=(x,y,t,anchor='start')=>'<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'">'+t+'</text>';
const line=(x,y,u,v)=>'<line x1="'+x+'" y1="'+y+'" x2="'+u+'" y2="'+v+'" stroke="currentColor" opacity=".25"/>';
const bar=(x,y,w,h,c,t)=>'<rect rx="2" x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+c+'"><title>'+t+'</title></rect>';
let mode=0,scenario=-1,metric=0;
function abChart(){
 const w=$('ab').clientWidth,l=w<440?118:151,r=w-54;
 const values=a.map(x=>mode===2?x.elapsed_s:x.mean_sharpe),lo=Math.min(0,...values),hi=Math.max(0,...values);
 const x=v=>l+(v-lo)/(hi-lo)*(r-l);
 let out=line(x(0),0,x(0),370);
 values.forEach((v,i)=>{
  const y=i*31+16,c=mode===2?colors[0]:v>=0?colors[2]:colors[4];
  out+=txt(0,y+4,labels[i])+bar(Math.min(x(v),x(0)),y-8,Math.abs(x(v)-x(0)),16,i?c:colors[1],a[i].variant+' · '+sh(a[i].mean_sharpe)+' / '+fmt(a[i].elapsed_s)+' s')+txt(w-1,y+4,fmt(v,mode!==2),'end')
 });
 put('ab',out);put('caption',mode===2?'单位为秒，越短越快。仅监督学习耗时最短。':'竖线为零，金色为完整模型。去掉 DiT、去掉差分注意力或仅监督学习时，平均夏普转正。')
}
function marketChart(){
 const w=$('market').clientWidth,key=['return','sharpe','max_dd'][metric],format=v=>fmt(v,metric!==2,metric!==1);
 const groups=scenario<0?markets.map((_,i)=>i):[scenario];
 const val=(i,j)=>models[i].scenarios[j][key],vs=groups.flatMap(j=>ids.map(i=>val(i,j))).filter(v=>v!=null);
 const lo=Math.min(0,...vs),hi=Math.max(0,...vs),y=v=>20+184*(hi-v)/(hi-lo||1);
 const step=(w-58)/groups.length,bw=Math.min(68,step*.86/ids.length);
 let out='';
 for(const v of new Set([hi,0,lo]))out+=line(55,y(v),w,y(v))+txt(52,y(v)+4,format(v),'end');
 groups.forEach((j,g)=>{
  const mid=56+(g+.5)*step;
  if(scenario<0)out+=txt(mid,232,markets[j],'middle');
  ids.forEach((i,k)=>{
   const v=val(i,j),x=mid+(k-ids.length/2)*bw;
   if(v!=null)out+=bar(x+1,Math.min(y(v),y(0)),Math.max(1,bw-2),Math.abs(y(v)-y(0)),colors[i],markets[j]+' · '+names[i]+' '+format(v));
   if(scenario>=0&&w>540)out+=txt(x+bw/2,231,format(v),'middle')
  })
 });
 put('market',out);
 put('context',scenario<0?'图中按市场分组，下表列出六场景均值。':full.scenarios[scenario].scenario+' · 各柱按图例顺序排列。');
 const rows=ids.map(i=>{
  const m=models[i],get=k=>scenario<0?m['mean_'+k]:m.scenarios[scenario][k];
  return [names[i],ret(get('return')),sh(get('sharpe')),fmt(get('max_dd'),false,true),fmt(get('turnover')),...(compact?[]:[sh(get('calmar')),fmt(get('dir_acc'),false,true),scenario<0?fmt(m.elapsed_s):'—'])]
 });
 table('summary',['策略','收益','夏普','最大回撤','换手',...(compact?[]:['Calmar','方向准确率','耗时 / 秒'])],rows,ids.indexOf(2))
}
put('legend',ids.map(i=>'<span><i style="background:'+colors[i]+'"></i>'+names[i]+'</span>').join(''));
controls('mode',compact?['平均夏普']:['平均夏普','运行耗时 / 秒'],i=>{mode=i*2;abChart()});
controls('tabs',['全部场景',...markets],i=>{scenario=i-1;marketChart()});
controls('metric',['收益率','夏普','最大回撤'],i=>{metric=i;marketChart()});
window.addEventListener('resize',()=>{abChart();marketChart()});
"""


def build(data, compact):
    body = BODY.replace("@PIPE@", "" if compact else PIPE)
    body = body.replace("@A@", "" if compact else "02　").replace("@B@", "" if compact else "03　")
    if not compact:
        body = HERO + body + END
    script = SCRIPT.replace("@COMPACT@", json.dumps(compact)).replace(
        "@DATA@", json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    )
    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>FinanceTransform V3 · 消融与剪枝</title>
<style>{STYLE}{'' if compact else LONG}</style></head>
<body><main>{body}</main><script>{script}</script></body></html>"""


if __name__ == "__main__":
    data = dataset()
    for compact, name in enumerate(("final_report", "inline_preview")):
        path = ROOT / f"v3_{name}.html"
        path.write_text(build(data, bool(compact)), encoding="utf-8")
        print(path, path.stat().st_size, "bytes")

