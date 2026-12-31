import wasmUrl from '@generated/cluster-builder-parser/inspect.wasm';
import '@generated/cluster-builder-parser/wasm_exec.js';

let parser;

async function start() {
    const go = new globalThis.Go();
    const response = await fetch(wasmUrl);
    if (!response.ok) throw new Error('Could not load the Terraform parser.');
    const {instance} = await WebAssembly.instantiate(await response.arrayBuffer(), go.importObject);
    go.run(instance);
    return globalThis.inspectAiOnEksTfvars;
}

export async function inspectFile(file, defaults = false) {
    const source = new TextDecoder('utf-8', {fatal: true, ignoreBOM: true}).decode(await file.arrayBuffer());
    parser ??= start().catch((error) => {parser = undefined; throw error;});
    const inspect = await parser;
    const {entries, error} = JSON.parse(inspect(source, defaults));
    if (error) throw new Error(error);
    return {source, entries: entries ?? []};
}

export async function validateFile(source) {
    const inspect = await parser;
    const result = JSON.parse(inspect(source, false));
    if (result.error) throw new Error(result.error);
}
