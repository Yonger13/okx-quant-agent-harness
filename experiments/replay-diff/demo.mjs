// Node.js 18+. Offline, synthetic, no dependencies or exchange connectivity.
import assert from 'node:assert/strict';
import {readFileSync,writeFileSync,mkdirSync} from 'node:fs';
import {join} from 'node:path';
import {createHash} from 'node:crypto';

const eq=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
const sha=x=>createHash('sha256').update(JSON.stringify(x)).digest('hex');
const v='okx-diff-demo/1';
const start=()=>({status:'absent',seen:new Set(),acceptedSats:0,btcSats:0,usdtMicro:1000000000});
const state=s=>({oms:s.status,merge:s.acceptedSats,ledger:[s.btcSats,s.usdtMicro]});
function step(s,e,variant) {
  if(e.type==='submit') s.status='pending';
  if(e.type==='live' && (s.status!=='canceled'||variant==='allow-regression')) s.status='live';
  if(e.type==='cancel') s.status='canceled';
  if(e.type==='fill'){
    const key=[e.order,e.trade,...(variant==='key-by-feed'?[e.feed]:[])].join('/');
    if(!s.seen.has(key)){
      s.seen.add(key);s.acceptedSats+=e.qtySats;
      s.btcSats+=e.qtySats;s.usdtMicro-=e.costMicro;
      if(e.feeCcy==='BTC' && variant!=='quote-only') s.btcSats-=e.feeUnits;
      else s.usdtMicro-=e.feeCcy==='BTC'?e.feeUnits/100:e.feeUnits;
      assert(Number.isSafeInteger(s.usdtMicro)&&Number.isSafeInteger(s.btcSats));
    }
  }
}
// The two inputs are paired by a stable synthetic event ID. In a real capture,
// independent venue sequences must first be aligned by business intent.
function run(trace) {
  const a=start(),b=start(),seen=new Set();let first=null;
  if(!trace.complete)return {outcome:'insufficient-evidence',first:null,endDiff:null};
  for(const e of trace.events){
    if(seen.has(e.id)||e.requires.some(id=>!seen.has(id)))return {outcome:'invalid'};
    seen.add(e.id);
    const {other,...left}=e,right={...left,...other};
    step(a,left,'reference');step(b,right,trace.variant);
    const x={input:left,...state(a)},y={input:right,...state(b)};
    for(const stage of ['input','oms','merge','ledger']){
      if(!first&&!eq(x[stage],y[stage]))first={event:e.id,stage,left:x[stage],right:y[stage]};
    }
  }
  return {outcome:!first?'equal':first.stage==='input'?'different-input':'internal-difference',
    first,endDiff:!eq(state(a),state(b)),end:[state(a),state(b)]};
}
// Remove contiguous blocks, then prove that dropping any one retained event
// either violates a declared prerequisite or changes the observed signature.
function reduce(trace,signature){
  let events=trace.events.slice(),trials=0;
  const keeps=c=>{trials++;return eq(run({...trace,events:c}).first,signature)};
  for(let size=Math.max(1,Math.floor(events.length/2));size>=1;size=Math.floor(size/2)){
    for(let i=0;i<events.length;){
      const c=events.slice(0,i).concat(events.slice(i+size));
      if(keeps(c)){events=c;i=0}else i+=size;
    }
  }
  const irreducible=events.every((_,i)=>!keeps(events.filter((__,j)=>i!==j)));
  assert(irreducible);assert(keeps(events));
  return {events,irreducible,trials};
}
const sub={id:'s',type:'submit',order:'O1',requires:[]};
const live={id:'l',type:'live',order:'O1',requires:['s']};
const cancel={id:'c',type:'cancel',order:'O1',requires:['s']};
const fill={id:'f',type:'fill',order:'O1',trade:'T1',feed:'ws',qtySats:100000,
  costMicro:59900000,feeCcy:'USDT',feeUnits:59900,requires:['s']};
const dup={...fill,id:'r',feed:'rest'};
const stale={...live,id:'late',requires:['s']};
function fixture(name,variant,core,expected,complete=true){
  // Explicit distractors. The experiment does not estimate a real compression ratio.
  const events=core.flatMap((e,i)=>[...Array.from({length:3},(_,j)=>({
    id:'t'+i+'-'+j,type:'ticker',px:59900+i+j,requires:[]})),e]);
  return {name,trace:{schema:v,complete,variant,events},expected};
}
const cases=[
  fixture('duplicate','key-by-feed',[sub,live,fill,dup,cancel],['internal-difference','merge','r',true,3]),
  fixture('fee-currency','quote-only',[sub,live,{...fill,feeCcy:'BTC',feeUnits:1000},cancel],['internal-difference','ledger','f',true,2]),
  fixture('temporary-regression','allow-regression',[sub,cancel,stale,{...cancel,id:'c2'}],['internal-difference','oms','late',false,3]),
  fixture('same-input','reference',[sub,live,fill,dup,cancel,stale],['equal',null,null,false,0]),
  fixture('different-execution','reference',[sub,live,{...fill,other:{costMicro:59910000}},cancel],['different-input','input','f',true,0]),
  fixture('missing-capture','reference',[sub,live,cancel],['insufficient-evidence',null,null,null,0],false)
];
function checkPack(p){
  assert.equal(p.trace.schema,v);assert.equal(sha(p.trace),p.hash);
  const got=run(p.trace);assert.deepEqual(got.first,p.signature);
  assert.equal(got.outcome,'internal-difference');
  assert(p.trace.events.every((_,i)=>!eq(run({...p.trace,events:p.trace.events.filter((__,j)=>i!==j)}).first,p.signature)));
  return got;
}
if(process.argv[2]==='replay'){
  const p=JSON.parse(readFileSync(process.argv[3],'utf8'));
  console.log(JSON.stringify(checkPack(p),null,2));
}else{
  const out=process.argv[2]||'out';mkdirSync(out,{recursive:true});
  const rows=[];
  for(const {name,trace,expected} of cases){
    const got=run(trace);
    const sm=got.outcome==='internal-difference'?reduce(trace,got.first):null;
    assert.deepEqual([got.outcome,got.first?.stage??null,got.first?.event??null,got.endDiff,sm?.events.length??0],expected);
    if(name==='duplicate')assert.deepEqual(got.end[0].ledger,[100000,940040100]);
    if(name==='fee-currency')assert.deepEqual(got.end[0].ledger,[99000,940100000]);
    if(name==='temporary-regression')assert.equal(got.first.left,'canceled');
    if(sm){
      const small={...trace,events:sm.events},pack={trace:small,hash:sha(small),signature:got.first};
      checkPack(pack);writeFileSync(join(out,name+'.json'),JSON.stringify(pack,null,2)+'\n');
    }
    rows.push({name,inputCount:trace.events.length,retained:sm?.events.length??null,
      retainedIds:sm?.events.map(e=>e.id)??null,checks:sm?.trials??null,...got});
  }
  writeFileSync(join(out,'results.json'),JSON.stringify(rows,null,2)+'\n');
  console.table(rows.map(({name,inputCount,retained,first,endDiff,outcome})=>({name,inputCount,retained,stage:first?.stage,endDiff,outcome})));
}
