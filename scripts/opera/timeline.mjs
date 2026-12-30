// Run in scripts/opera with node timeline.mjs [output directory].
import fs from 'node:fs';
import path from 'node:path';
import assert from 'node:assert/strict';
const out=process.argv[2]||'.';
const source=fs.readFileSync('TIMELINE.md','utf8');
const colors={起点:'#486584',发现:'#2160a0',修正:'#974519',受挫:'#974519',突破:'#007260',探索:'#486584',候选:'#6749a3'};
const items=source.split('\n---\n')[0].split('\n## ').slice(1).map((s,i)=>{
 const [head,key,...body]=s.trim().split('\n\n');
 const [id,date,type,title]=head.split(' · ');
 const [scope,stat]=key.replaceAll('**','').split('｜');
 const refs=Array.from(body.pop().matchAll(/\[([^\]]+)\]\(([^)]+)\)/g),m=>({text:m[1],file:m[2]}));
 assert(+id===i+1 && colors[type] && stat && refs.length && body.length===2);
 for(const r of refs)assert(fs.existsSync(r.file),r.file);
 return {id,date,type,title,scope,stat,body,refs,c:colors[type]};
});
assert.equal(items.length,14);
const esc=s=>s.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const txt=(x,y,size,s,c='#143247',weight=400)=>`<text x="${x}" y="${y}" font-size="${size}" font-weight="${weight}" fill="${c}">${esc(s)}</text>`;
const svg=`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 1570" width="1120" height="1570" role="img" aria-labelledby="t d">
<title id="t">OPERA 研究时间线</title><desc id="d">从题干与解释的消融，到监督语义难度和学生内排序的十四步。</desc>
<rect width="1120" height="1570" fill="#f5f7f8"/><g font-family="Inter, Arial, PingFang SC, Microsoft YaHei, Noto Sans CJK SC, sans-serif">
<rect width="1120" height="175" fill="#102f44"/>
${txt(46,43,18,'OPERA    /    RESEARCH NOTES                                        2026.12.25 – 12.30','#8ae3ce',600)}
${txt(46,100,40,'从选项解释到学生内排序','#fff',700)}
${txt(46,143,19,'九章三年级中文开发实验     /     每行独立比较，短历史与完整 KT 分开解读','#d1e2ed')}
<path d="M161 223V1420" stroke="#a0b7c3" stroke-width="3"/>
${items.map(({id,date,c,type,title,scope,stat},i)=>{
 const y=226+92*i;
 return `<g>${txt(23,y+6,19,date,'#486276',600)}<circle cx="161" cy="${y}" r="20" fill="${c}"/>${txt(151,y+6,17,id,'white',700)}
 <rect x="205" y="${y-37}" width="886" height="82" rx="10" fill="white"/>
 ${txt(227,y-4,18,type,c,700)}${txt(296,y-4,22,title,'#153246',700)}
 ${txt(227,y+27,18,scope+'    /    '+stat,'#405c6e')}</g>`;
}).join('')}
<rect x="30" y="1480" width="1060" height="68" rx="12" fill="#dfeeea"/>
${txt(50,1522,19,'当前判断    C26 用于解释个人排序收益    ·    C27 用于验证整体收益    ·    两者均待跨折检验','#155d54',600)}
</g></svg>`;
fs.writeFileSync(path.join(out,'timeline.svg'),svg);
const url='https://github.com/brothore/pykt-toolkit/blob/feat/opera-qwen-embedding/scripts/opera/';
const html=`<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>OPERA｜14 个研究节点</title><style>
*{box-sizing:border-box}body{margin:auto;font:16px/1.72 system-ui,sans-serif;color:#143247;background:#f2f5f6}main,header>div,nav>div{max-width:980px;margin:auto;padding:18px 22px}header{background:#102f44;color:#fff;padding:20px 0}header small{color:#8ae3ce;letter-spacing:2px}h1{font-size:clamp(26px,5vw,40px);margin:12px 0}header p{color:#d1e2ed;margin:0}nav{position:sticky;top:0;background:#f2f5f6ed;z-index:2;border-bottom:1px solid #d8e2e7}nav>div{display:flex;gap:6px;flex-wrap:wrap;padding-block:10px}button{color:#26465c;background:white;border:1px solid #c6d6dd;border-radius:20px;padding:7px 13px;font:inherit;font-size:14px;cursor:pointer}button[aria-pressed=true]{background:#143247;color:white}details{margin:0 0 14px 18px;background:white;border-left:4px solid var(--c);border-radius:0 12px 12px 0;position:relative;padding:14px 22px 14px 33px}details:before{position:absolute;content:attr(data-i);background:var(--c);color:white;border-radius:50%;width:38px;line-height:38px;left:-21px;top:18px;text-align:center;font-weight:700}summary{cursor:pointer;display:block}summary:after{content:'＋';position:absolute;right:14px;top:10px;color:#587588}details[open] summary:after{content:'－'}small{color:var(--c);font-weight:700}h2{font-size:20px;line-height:1.4;margin:4px 0}summary span{color:#456276;font-size:15px}a{color:#00685e;margin-right:15px}footer{margin:22px 0;color:#405c6e}details[hidden]{display:none}@media print{nav{display:none}details{break-inside:avoid}}@media(max-width:520px){main{padding:12px 8px}details{padding:12px 14px 12px 26px}h2{font-size:18px}nav{position:static}}
</style><header><div><small>OPERA    /    2026.12.25 – 12.30</small><h1>从选项解释到学生内排序</h1>
<p>九章三年级中文 · 14 个节点 · 点击展开实验、判断与出处。完整 KT 以开发折 0 的 windowauclate_mean 为准。短历史树与生成质量单独标注，无正式测试结论。</p></div></header>
<nav><div><button data-v="all" aria-pressed="true">全部节点</button><button data-v="突破,发现,候选">发现与候选</button><button data-v="受挫,修正">失败与修正</button><button id="toggle">展开全部</button></div></nav><main>
${items.map(x=>`<details data-i="${x.id}" data-type="${x.type}" style="--c:${x.c}" ${x.id==='13'?'open':''}><summary><small>${x.date}　·　${x.type}　/　${x.scope}</small><h2>${esc(x.title)}</h2><span>${esc(x.stat)}</span></summary>${x.body.map(s=>'<p>'+esc(s)+'</p>').join('')}${x.refs.map(r=>'<a href="'+url+r.file+'">'+r.text+' ↗</a>').join('')}</details>`).join('')}
<footer>完整 KT 使用 327 名学生的 5,063 个目标，219 人参与学生平均。KT seed 42。不同基线的提升不能相加。<a href="${url}TIMELINE.md">轮次和比较口径 ↗</a></footer></main>
<script>
const nodes=[...document.querySelectorAll('details')],buttons=[...document.querySelectorAll('[data-v]')],toggle=document.querySelector('#toggle');
function sync(){toggle.textContent=nodes.every(n=>n.hidden||n.open)?'收起全部':'展开全部'}
for(const n of nodes)n.ontoggle=sync;
for(const b of buttons)b.onclick=()=>{for(const k of buttons)k.setAttribute('aria-pressed',String(k===b));for(const n of nodes)n.hidden=b.dataset.v!=='all'&&!b.dataset.v.split(',').includes(n.dataset.type);sync();window.scrollTo(0,0)};
toggle.onclick=()=>{const expand=nodes.some(n=>!n.hidden&&!n.open);for(const n of nodes)if(!n.hidden)n.open=expand;sync()};
window.onbeforeprint=()=>nodes.forEach(n=>{n.hidden=false;n.open=true});
</script></html>`;
fs.writeFileSync(path.join(out,'timeline.html'),html);
