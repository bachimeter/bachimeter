// Two jobs, both on the user's own computer:
// 1. add the two headers that let the browser use several processor cores (GitHub Pages can't send them);
// 2. show the finished report at its own address, from this browser's storage.
self.addEventListener('install',()=>self.skipWaiting());
self.addEventListener('activate',e=>e.waitUntil(self.clients.claim()));
self.addEventListener('fetch',e=>{
 const r=e.request,mine=new URL(r.url).origin===location.origin;
 if(r.method!=='GET'||!mine||r.cache==='only-if-cached'&&r.mode!=='same-origin')return;
 e.respondWith((async()=>{
  const saved=r.mode==='navigate'&&await(await caches.open('bachimeter-report')).match(r.url);
  const a=saved||await fetch(r);
  if(!a.status||a.type==='opaque'||a.type==='opaqueredirect')return a;
  const h=new Headers(a.headers);
  h.set('Cross-Origin-Opener-Policy','same-origin');h.set('Cross-Origin-Embedder-Policy','require-corp');h.set('Cross-Origin-Resource-Policy','same-origin');
  return new Response(a.body,{status:a.status,statusText:a.statusText,headers:h})})())});
