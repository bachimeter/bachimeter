// Speech-to-text: Whisper, running inside the browser. It only writes down the words.
// It uses the graphics chip where the browser allows that, and the processor otherwise.
const[models,want]=JSON.parse(self.name||'["",""]');let ready,gpu;
async function open(model,useGpu){
 const{env,pipeline}=await import(useGpu?'./vendor/transformers-gpu.js':'./vendor/transformers-cpu.js');
 if(models){env.allowLocalModels=true;env.localModelPath=models}else env.allowLocalModels=false;
 const wasm=env.backends.onnx.wasm;
 wasm.wasmPaths=new URL('./vendor/ort/',import.meta.url).href;
 wasm.numThreads=self.crossOriginIsolated?Math.min(8,navigator.hardwareConcurrency||2):1;
 // The decoder is q4 and not q8: the q8 one loses nearly all punctuation, which pauses and uptalk rely on.
 return pipeline('automatic-speech-recognition',model,{device:useGpu?'webgpu':'wasm',dtype:useGpu?'q4':{encoder_model:'q8',decoder_model_merged:'q4'}})}
async function pick(model){
 gpu=want!=='cpu'&&!!await navigator.gpu?.requestAdapter().then(a=>a&&(want==='gpu'||!a.info?.isFallbackAdapter)).catch(()=>null);
 if(gpu)try{return await open(model,true)}catch(e){console.warn('No graphics chip:',e?.message);gpu=false}
 return open(model,false)}
async function write(m){
 const asr=await ready,out=[];let from=0;
 // Whisper sometimes stops before the end of a piece; what is left is then read again.
 for(let n=0;n<3&&m.samples.length-from>16000;n++){
  const x=m.samples.subarray(from),r=await asr(x,{return_timestamps:'word',max_new_tokens:440}),at=from/16000;
  const got=(r.chunks||[]).map(c=>[c.text,(c.timestamp[0]??0)+at,(c.timestamp[1]??c.timestamp[0]??0)+at]);
  out.push(...got);if(!got.length)break;
  const end=Math.round(got.at(-1)[2]*16000);if(m.samples.length-end<4*16000||end<=from)break;from=end}
 return out}
onmessage=async({data:m})=>{try{
 ready??=pick(m.model);await ready;
 if(m.load)return postMessage({id:m.id,data:gpu?'gpu':'cpu'});
 let words;
 try{words=await(gpu?Promise.race([write(m),new Promise((_,no)=>setTimeout(no,60000,Error('too slow')))]):write(m))}catch(e){if(!gpu)throw e;console.warn('Graphics chip:',e?.message)}
 // Some graphics drivers fail, take minutes, or answer with nothing or nonsense. The processor then takes over.
 const secs=m.samples.length/16000;
 if(gpu&&(!words||secs>5&&(words.length<secs*.4||words.length>secs*9))){
  ready.then(p=>p.dispose()).catch(()=>{});
  gpu=false;ready=open(m.model,false);words=await write(m)}
 postMessage({id:m.id,data:words})
}catch(e){ready=undefined;postMessage({id:m.id,error:'Speech-to-text could not start: '+(e?.message||e)})}};
