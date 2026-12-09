const own = (object, key) => Object.hasOwn(object, key);

export const clusterFields = [
    'name', 'region', 'eks_cluster_version', 'enable_eks_auto_mode',
    'vpc_cidr', 'availability_zones_count', 'single_nat_gateway',
    'acm_certificate_domain', 'allowed_inbound_cidrs',
];

const explicit = new Set(clusterFields.slice(0, 3));

export function initialValue(variable, preset) {
    return own(preset.values, variable.name) ? preset.values[variable.name] : variable.default;
}

function quote(value) {
    const escaped = value.replace(/[$%]\{/g, (start) => start[0] + start)
        .replace(/["\\\x00-\x1f]/g, (c) => {
            if (c === '"' || c === '\\') return `\\${c}`;
            return `\\u${c.charCodeAt(0).toString(16).padStart(4, '0')}`;
        });
    return `"${escaped}"`;
}

function hcl(value, indent = '') {
    if (typeof value === 'string') return quote(value);
    if (value === null || typeof value !== 'object') return String(value);
    if (Array.isArray(value)) return `[${value.map((item) => hcl(item, indent)).join(', ')}]`;
    const entries = Object.entries(value);
    if (!entries.length) return '{}';
    const next = `${indent}  `;
    return `{\n${entries.map(([key, item]) => `${next}${quote(key)} = ${hcl(item, next)}`).join('\n')}\n${indent}}`;
}

function finite(value) {
    if (typeof value === 'number') return Number.isFinite(value);
    if (value && typeof value === 'object') return Object.values(value).every(finite);
    return true;
}

function matches(value, type) {
    if (type === 'any' || value === null) return finite(value);
    if (['string', 'bool', 'number'].includes(type)) {
        return type === 'number' ? Number.isFinite(value) : typeof value === (type === 'bool' ? 'boolean' : type);
    }
    const list = type.match(/^list\((string|bool|number)\)$/);
    if (list) return Array.isArray(value) && value.every((item) => matches(item, list[1]));
    const map = type.match(/^map\((string|bool|number)\)$/);
    if (map) return typeof value === 'object' && !Array.isArray(value) && Object.values(value).every((item) => matches(item, map[1]));
    // Terraform validates richer constraints (objects, tuples, and sets).
    return finite(value);
}

export function parseInput(raw, type) {
    try {
        const value = type === 'string' || type === 'bool' ? raw : JSON.parse(raw);
        return matches(value, type) ? {value, source: hcl(value)} : null;
    } catch {
        return null;
    }
}

export function buildBlueprint(catalog, preset, changes) {
    const issues = [];
    const values = {};
    const output = [];
    for (const variable of catalog.variables) {
        const {name, type, sensitive, required} = variable;
        if (sensitive) continue;
        const edited = own(changes, name);
        let value = initialValue(variable, preset);
        if (edited) {
            const raw = changes[name];
            try {
                if (type === 'string' || type === 'bool') value = raw;
                else value = JSON.parse(raw);
            } catch {
                issues.push({name, kind: 'type', type});
                continue;
            }
        }
        if (value === undefined || (required && type === 'string' && !value.trim())) {
            if (required) issues.push({name, kind: 'required'});
            continue;
        }
        if (!matches(value, type) || (value === null && (edited || explicit.has(name)))) {
            issues.push({name, kind: 'type', type});
            continue;
        }
        if (explicit.has(name) && !/^[\w.-]+$/.test(value)) {
            issues.push({name, kind: 'basic'});
            continue;
        }
        values[name] = value;
        if (explicit.has(name) || own(preset.values, name) || (edited && hcl(value) !== hcl(variable.default ?? null))) {
            output.push(`${name} = ${hcl(value)}`);
        }
    }
    const usesDomain = values.enable_gitlab || values.enable_external_dns || values.enable_mcp_gateway_registry
        || (values.jupyter_hub_auth_mechanism != null && values.jupyter_hub_auth_mechanism !== 'dummy');
    if (usesDomain && !values.acm_certificate_domain?.trim()) issues.push({name: 'acm_certificate_domain', kind: 'domain'});
    return {
        issues,
        publicIngress: usesDomain && /(?:^|,)\s*(?:0\.0\.0\.0\/0|::\/0)\s*(?:,|$)/.test(values.allowed_inbound_cidrs ?? ''),
        text: `# AI on EKS cluster builder\n# Source revision: ${catalog.revision}\n# Starting blueprint: ${preset.path}/terraform/blueprint.tfvars\n\n${output.join('\n')}\n`,
    };
}
