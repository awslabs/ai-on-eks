import {parseInput} from './tfvars.mjs';

// Only these workload add-ons can be enabled in the restricted editor. Cluster
// services and compute toggles (including CNI, CSI, DRA and Auto Mode) stay locked.
const workloadAddons = new Set([
    'enable_argo_events', 'enable_argo_workflows', 'enable_gitlab', 'enable_jupyter_enterprise_gateway',
    'enable_jupyterhub', 'enable_kuberay_operator', 'enable_langfuse', 'enable_mcp_gateway_registry',
    'enable_milvus', 'enable_mlflow_tracking', 'enable_selenium_grid',
]);
const domainAddons = new Set(['enable_gitlab', 'enable_mcp_gateway_registry']);
const prerequisites = new Set(['acm_certificate_domain', 'allowed_inbound_cidrs']);
const managed = 'enable_cluster_addons';

export function encodeInput(value, type) {
    if (value === null) return 'null';
    return type === 'string' || type === 'bool' ? value : JSON.stringify(value, null, 2);
}

export function createUpdate(catalog, source, entries, useSiteDefaults, defaults = []) {
    const attributes = new Map(entries.map((entry) => [entry.name, entry]));
    const deployedDefaults = new Map(defaults.map((entry) => [entry.name, entry.value]));
    const variables = catalog.variables.filter((v) => !v.sensitive && (useSiteDefaults || attributes.has(v.name) || deployedDefaults.has(v.name))).map((v) => ({
        ...v,
        default: useSiteDefaults ? v.default : deployedDefaults.get(v.name),
        entry: attributes.get(v.name),
    }));
    const bytes = new TextEncoder().encode(source);
    const decoder = new TextDecoder('utf-8', {ignoreBOM: true});
    const slice = (start, end) => decoder.decode(bytes.subarray(start, end));
    const eol = source.includes('\r\n') ? '\r\n' : '\n';
    const value = (v) => v.entry ? v.entry.value : v.default;
    const editable = (v) => !v.entry || Object.hasOwn(v.entry, 'value');
    const canEnable = (v) => workloadAddons.has(v.name) && typeof value(v) === 'boolean'
        && (!domainAddons.has(v.name) || variables.some((item) => prerequisites.has(item.name) && item.name === 'acm_certificate_domain' && editable(item)));
    const canEdit = (v, mode) => editable(v) && (mode === 'edit' || canEnable(v)
        || (prerequisites.has(v.name) && value(v) !== undefined));
    const addons = variables.find((v) => v.name === managed);
    const baselineMap = addons && value(addons);
    const managedKeys = baselineMap && typeof baselineMap === 'object' && !Array.isArray(baselineMap)
        && (!addons.entry || addons.entry.object)
        && Object.values(baselineMap).every((v) => typeof v === 'boolean')
        ? Object.keys({...addons.default, ...baselineMap}).sort()
        : [];
    return {variables, attributes, bytes, slice, eol, value, canEdit, addons, managedKeys, source};
}

function parseEdit(raw, type) {
    if (raw === 'null' && type !== 'string' && type !== 'bool') return {value: null, source: 'null'};
    return parseInput(raw, type);
}

export function updateBlueprint(model, mode, changes, addedKeys) {
    const {variables, bytes, slice, eol, value, canEdit, addons, managedKeys, source} = model;
    const edits = [];
    const diff = [];
    const errors = [];
    const additions = [];
    const formatted = (text) => text.replaceAll('\n', eol);
    const replace = (entry, next) => edits.push({start: entry.span.start, end: entry.span.end, text: formatted(next)});
    const add = (name, next) => additions.push(`${name} = ${formatted(next)}`);
    const changesDomain = variables.some((v) => domainAddons.has(v.name) && changes[v.name] === true && value(v) !== true);

    for (const v of variables) {
        if (!Object.hasOwn(changes, v.name) || !canEdit(v, mode)) continue;
        if (mode === 'addons' && ((prerequisites.has(v.name) && !changesDomain)
            || (!prerequisites.has(v.name) && changes[v.name] !== true))) continue;
        const parsed = parseEdit(changes[v.name], v.type);
        if (!parsed) {errors.push(v.name); continue;}
        if (JSON.stringify(value(v)) === JSON.stringify(parsed.value)) continue;
        const before = v.entry ? slice(v.entry.span.start, v.entry.span.end) : undefined;
        if (v.entry) replace(v.entry, parsed.source);
        else add(v.name, parsed.source);
        diff.push({name: v.name, before, after: parsed.source});
    }
    if (changesDomain) {
        const domain = variables.find((v) => v.name === 'acm_certificate_domain');
        if (!(changes.acm_certificate_domain ?? (domain && value(domain)))?.trim()) errors.push('acm_certificate_domain');
    }
    if (mode === 'addons' && addons && managedKeys.length) {
        const enabled = managedKeys.filter((name) => addedKeys[name] && value(addons)[name] !== true);
        const newMembers = [];
        for (const name of enabled) {
            const entry = addons.entry?.members?.find((member) => member.name === name);
            if (entry) replace(entry, 'true');
            else newMembers.push(name);
            diff.push({name: `${managed}.${name}`, before: Object.hasOwn(value(addons), name) ? String(value(addons)[name]) : undefined, after: 'true'});
        }
        if (enabled.length && !addons.entry) {
            const next = Object.fromEntries([...Object.entries(value(addons)), ...enabled.map((name) => [name, true])]);
            add(managed, parseInput(JSON.stringify(next), 'map(bool)').source);
        } else if (newMembers.length) {
            // Insert immediately before the closing brace, retaining existing
            // separators, value expressions, indentation, and comments.
            const end = addons.entry.span.end - 1;
            edits.push({start: end, end, text: `${eol}${newMembers.map((name) => `  ${JSON.stringify(name)} = true`).join(eol)}${eol}`});
        }
    }
    if (!diff.length) return {text: source, diff, errors, changesDomain};
    let out = '';
    let cursor = 0;
    for (const edit of edits.sort((a, b) => a.start - b.start)) {
        out += slice(cursor, edit.start) + edit.text;
        cursor = edit.end;
    }
    out += slice(cursor, bytes.length);
    if (additions.length) out += `${out && !out.endsWith('\n') ? eol : ''}${additions.join(eol)}${eol}`;
    return {text: out, diff, errors, changesDomain};
}
