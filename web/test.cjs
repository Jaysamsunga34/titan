// Run with Node 20 and jsdom 24. No external resources or network requests.
const {JSDOM}=require('jsdom'), assert=require('node:assert/strict');
let csv,download;
const {window:w}=new JSDOM(require('fs').readFileSync('index.html','utf8'),{
 runScripts:'dangerously',beforeParse(w){
 w.HTMLCanvasElement.prototype.getContext=()=>null;
 w.Blob=Blob;
 w.URL.createObjectURL=b=>{csv=b;return 'blob:test'};
 w.URL.revokeObjectURL=()=>{};
 w.HTMLAnchorElement.prototype.click=function(){download=this.download};
}});
const d=w.document, one=s=>d.querySelector(s);
(async()=>{
for(const [mode,expected] of [['metal','1.317×'],['linux','1.019×'],['repeat','1.024×']]){
 one('[data-run="'+mode+'"]').click();
 for(const model of ['','linear','residual']){
  one('#model').value=model;one('#model').onchange();
  if(!model)assert.equal(one('.card strong').textContent,expected);
  for(const metric of ['speed','latency']){
   one('#metric').value=metric;one('#metric').onchange();
   assert.equal(d.querySelectorAll('#rows tr').length,model?6:12);
   assert.equal(d.querySelectorAll('.group').length,6);
   assert.equal(d.querySelectorAll('.bar').length,model?6:12);
   one('[data-m="1153"]').click();assert.match(one('#readout').textContent,/1153/);
   one('#export').click();assert.ok(download.includes(mode));
   assert.equal((await csv.text()).split('\r\n').length,model?7:13);
  }
 }
}
assert.equal(d.querySelectorAll('#ecgrows tr').length,4);
console.log('18 dashboard combinations, batch selection, ECG and CSV checks passed');
w.close();
})().catch(e=>{console.error(e);process.exitCode=1});
