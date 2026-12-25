// Runs Bachimeter on the visitor's own device. The recording is only ever passed between this page
// and its own workers; nothing here sends it anywhere.
(()=>{
const MODEL='onnx-community/whisper-small.en_timestamped',q=new URLSearchParams(location.search),TEST=location.hostname==='127.0.0.1'&&q.get('models')||'';
const cores=navigator.hardwareConcurrency||2,phone=/Android|iPhone|iPad|Mobile/.test(navigator.userAgent)||navigator.maxTouchPoints>1&&/Mac/.test(navigator.userAgent);
const MANY=phone?1:Math.max(1,Math.min(4,cores-1));

// First visit: the service worker takes over, then the page reloads once so all cores can be used.
const sw=navigator.serviceWorker;
if(sw)(async()=>{try{
 await sw.register('sw.js');
 if(!crossOriginIsolated&&!sessionStorage.getItem('reloaded')){
  await sw.ready;if(!sw.controller)await new Promise(r=>sw.oncontrollerchange=r);
  sessionStorage.setItem('reloaded','1');if(!busy&&!touched)location.reload()}
 }catch{}})();
let busy=false,touched=false;addEventListener('pointerdown',()=>touched=true,{once:true});addEventListener('keydown',()=>touched=true,{once:true});

let n=0,pool=[],ear=null;
function start(url,name){
 const w=new Worker(url,{type:'module',name}),waiting=new Map();
 const all=e=>{for(const[,no]of waiting.values())no(e);waiting.clear();w.broken=true};
 w.call=(m,move)=>new Promise((ok,no)=>{waiting.set(++n,[ok,no]);w.postMessage({...m,id:n},move||[])});
 w.onerror=e=>all(Error(e.message||'Part of the page could not be loaded. Check the connection and try again.'));
 w.onmessage=async({data:m})=>{
  if(m.step)return console.info(((performance.now()/1000)|0)+' s',m.step);
  if(m.failed)return all(Error(m.failed));
  if(m.ask){try{w.postMessage({answer:m.ask,data:await helps[m.what](m.data)})}catch(e){w.postMessage({answer:m.ask,error:e.message})}return}
  if(m.id&&waiting.has(m.id)){const[ok,no]=waiting.get(m.id);waiting.delete(m.id);m.error?no(Error(m.error)):ok(m.data)}};
 return w}
const helps={
 hear:samples=>ear.call({model:MODEL,samples}),
 async share(jobs){
  const out=[];let next=0;
  await Promise.all(pool.map(async w=>{while(next<jobs.length){const i=next++;out[i]=await w.call({job:jobs[i]})}}));
  return out},
 // Formats the Python side can't open (m4a, video files, ...) are decoded by the browser.
 async decode(){
  const c=new OfflineAudioContext(1,1,48000),b=await c.decodeAudioData(await current.arrayBuffer());
  return{rate:b.sampleRate,parts:Array.from({length:b.numberOfChannels},(_,i)=>b.getChannelData(i).slice())}}};
let current=null;
function warm(){
 if(pool.some(w=>w.broken)){pool.forEach(w=>w.terminate());pool=[]}
 while(pool.length<MANY)pool.push(start('py-worker.js'));
 if(!ear||ear.broken){ear?.terminate();ear=start('whisper-worker.js',JSON.stringify([TEST,q.get('use')||'']));ear.call({load:true,model:MODEL}).then(d=>console.info('Speech-to-text runs on the '+d),()=>{})}}

async function score(clip,from,to){
 const num=t=>{if(!String(t).trim())return;const v=Number(t);if(!isFinite(v))throw Error('Start and end must be numbers of seconds.');return v};
 const start=num(from),end=num(to);
 if(clip.size>600*1024*1024)throw Error('Choose a recording under 600 MB.');
 busy=true;current=clip;warm();let lock;
 try{lock=await navigator.wakeLock?.request('screen')}catch{}
 try{
  const audio=await clip.arrayBuffer(),name=clip.name.replace(/\.[^.]*$/,'').slice(0,120)||'Recording';
  const html=await pool[0].call({audio,name,start,end,model:'small.en (browser)'},[audio]);
  return await keep(html)
 }finally{busy=false;current=null;lock?.release().catch(()=>{});if(phone){ear?.terminate();ear=null}}}

// Only the newest report is kept, in this browser, so reloading it works.
async function keep(html){
 try{if(sw?.controller){
  await caches.delete('bachimeter-report');const c=await caches.open('bachimeter-report'),url=new URL('report-'+Date.now().toString(36),location.href.split('?')[0]).href;
  await c.put(url,new Response(html,{headers:{'Content-Type':'text/html; charset=utf-8'}}));return()=>location.href=url}
 }catch{}
 return()=>{document.open();document.write(html);document.close()}}
window.bachimeter={warm,score};
})();
