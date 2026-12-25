// Runs the same Python code as the desktop app, inside the browser.
import{loadPyodide}from'./vendor/pyodide/pyodide.mjs';
const here=new URL('./',import.meta.url).href;let n=0;const waiting=new Map();
const ask=(what,data,move)=>new Promise((ok,no)=>{waiting.set(++n,[ok,no]);postMessage({ask:n,what,data},move||[])});
self.step=t=>postMessage({step:t});
self.hear=x=>ask('hear',x,[x.buffer]);
self.decode=()=>ask('decode');
self.share=jobs=>ask('share',jobs);
const ready=(async()=>{
 const files=await(await fetch(here+'files.json')).json();
 const py=await loadPyodide({indexURL:here+'vendor/pyodide/',packages:files.packages});
 await Promise.all(files.unpack.map(async([f,to])=>{const r=await fetch(here+f);if(!r.ok)throw Error('Could not load '+f);py.unpackArchive(await r.arrayBuffer(),'zip',{extractDir:to})}));
 py.FS.mkdirTree('/tmp');
 return{py,engine:py.pyimport('engine')}})();
ready.then(()=>postMessage({ready:true}),e=>postMessage({failed:String(e?.message||e)}));
onmessage=async({data:m})=>{
 if(m.answer){const[ok,no]=waiting.get(m.answer);waiting.delete(m.answer);return m.error?no(Error(m.error)):ok(m.data)}
 try{const{py,engine}=await ready;
  if(m.job)return postMessage({id:m.id,data:engine.work(m.job)});
  py.FS.writeFile('/tmp/speech',new Uint8Array(m.audio));
  const none=v=>v??undefined;
  const html=await engine.report('/tmp/speech',m.name,none(m.start),none(m.end),m.model);
  py.FS.unlink('/tmp/speech');postMessage({id:m.id,data:html})
 }catch(e){
  const t=String(e?.message||e).trim().split('\n').pop();
  postMessage({id:m.id,error:t.replace(/^(ValueError|OSError|(pyodide.ffi.)?JsException): (Error: )?/,'')})}};
