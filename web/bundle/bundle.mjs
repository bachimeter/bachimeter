// Bundles speech-to-text for the browser: node bundle.mjs OUTPUT_FOLDER
import { build } from 'esbuild';
const empty = { name: 'empty', setup(b) {
    b.onResolve({ filter: /^(node:.*|fs|path|url|stream|stream\/promises|sharp|onnxruntime-node|\.\/onnx-node\.js)$/ }, a => ({ path: a.path, namespace: 'empty' }));
    b.onLoad({ filter: /.*/, namespace: 'empty' }, () => ({ contents: 'module.exports={}', loader: 'js' }));
} };
for (const [name, alias] of [['gpu', {}], ['cpu', { 'onnxruntime-web/webgpu': 'onnxruntime-web/wasm' }]])
    await build({ entryPoints: ['slim.mjs'], bundle: true, format: 'esm', minify: true, platform: 'browser', alias, plugins: [empty], outfile: `${process.argv[2]}/transformers-${name}.js` });
