import React, {useMemo, useState} from 'react';
import Layout from '@theme/Layout';
import Link from '@docusaurus/Link';
import Translate, {translate} from '@docusaurus/Translate';
import setupTemplate from '!!raw-loader!./setup-cluster.sh';
import guard from '!!raw-loader!./guard-addon-plan.sh';
import ExistingCluster from './ExistingCluster';
import {buildBlueprint, clusterFields, initialValue} from './tfvars.mjs';
import styles from './styles.module.css';

const repository = 'https://github.com/awslabs/ai-on-eks';
const custom = 'infra/custom';
const mapControls = ['enable_cluster_addons', 'nodepools'];
const highlighted = [custom, 'infra/solutions/inference-ready-cluster', 'infra/solutions/agents-on-eks', 'infra/nvidia-dynamo'];

function saveFile(filename, contents) {
    const url = URL.createObjectURL(new Blob([contents], {type: 'text/plain;charset=utf-8'}));
    const link = document.createElement('a');
    link.href = url;
    link.download = filename;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function setupScript(revision, tfvars) {
    let delimiter = 'AI_ON_EKS_BLUEPRINT_EOF';
    const lines = new Set(tfvars.split('\n'));
    while (lines.has(delimiter)) delimiter += '_';
    return setupTemplate.replace('__BUILDER_REVISION__', () => revision)
        .replaceAll('__BLUEPRINT_END__', () => delimiter)
        .replace('__BLUEPRINT_CONTENT__\n', () => tfvars);
}

function presetLabel(path) {
    if (path === custom) return translate({id: 'builder.preset.custom', message: 'Custom cluster'});
    return path.split('/').at(-1).split('-').map((word) => {
        if (word === 'eks') return 'EKS';
        if (word === 'nvidia') return 'NVIDIA';
        return word[0].toUpperCase() + word.slice(1);
    }).join(' ');
}

function VariableField({variable, value, error, onChange, onReset, edited}) {
    const {name, description, type, validation, required} = variable;
    const id = `builder-${name}`;
    const props = {
        id,
        'aria-describedby': `${id}-help${error ? ` ${id}-error` : ''}`,
        'aria-invalid': error ? true : undefined,
        'aria-required': required || undefined,
    };
    return (
        <div className={styles.field}>
            <label htmlFor={id}><code>{name}</code></label>
            {type === 'bool' ? (
                <input {...props} type="checkbox" checked={value === true} onChange={(event) => onChange(event.target.checked)} />
            ) : type === 'string' || type === 'number' ? (
                <input {...props} type={type === 'number' ? 'number' : 'text'} step={type === 'number' ? 'any' : undefined} value={value ?? ''} onChange={(event) => onChange(event.target.value)} />
            ) : (
                <textarea {...props} rows={4} value={value ?? ''} onChange={(event) => onChange(event.target.value)} spellCheck={false} />
            )}
            <p id={`${id}-help`} className={styles.help}>
                <code>{type}</code>{description && ` · ${description}`}
                {validation?.map((message) => <span key={message}>{message}</span>)}
                {!['bool', 'string', 'number'].includes(type) && <span><Translate id="builder.field.json">Enter a JSON value.</Translate></span>}
            </p>
            {error && <p id={`${id}-error`} className={styles.error}>{error}</p>}
            {edited && <button type="button" className={styles.reset} onClick={onReset}><Translate id="builder.field.reset">Reset field</Translate></button>}
        </div>
    );
}

function MapField({variable, value, edited, onChange, onReset}) {
    const entries = {...variable.default, ...value};
    return (
        <fieldset className={styles.map}>
            <legend>{variable.name === 'nodepools' ? <Translate id="builder.nodepools">Node pools</Translate> : <Translate id="builder.eksAddons">EKS managed add-ons</Translate>}</legend>
            <p className={styles.help}>{variable.description}</p>
            <p className={styles.help}>
                {variable.name === 'nodepools'
                    ? <Translate id="builder.map.nodepoolHint">Unlisted entries use the defaults in nodepools.tf.</Translate>
                    : <Translate id="builder.map.addonHint">This map replaces Terraform’s add-on defaults. Not set omits that add-on from the map.</Translate>}
            </p>
            <div className={styles.mapRows}>
                {Object.keys(entries).map((key) => (
                    <label key={key}>
                        <code>{key}</code>
                        <select value={Object.hasOwn(value, key) ? String(value[key]) : ''} onChange={(event) => {
                            const next = {...value};
                            if (event.target.value === '') delete next[key];
                            else next[key] = event.target.value === 'true';
                            onChange(JSON.stringify(next));
                        }}>
                            <option value=""><Translate id="builder.map.unset">Not set</Translate></option>
                            <option value="true"><Translate id="builder.map.enabled">Enabled</Translate></option>
                            <option value="false"><Translate id="builder.map.disabled">Disabled</Translate></option>
                        </select>
                    </label>
                ))}
            </div>
            {edited && <button type="button" className={styles.reset} onClick={onReset}><Translate id="builder.field.reset">Reset field</Translate></button>}
        </fieldset>
    );
}

function issueMessage(issue) {
    if (!issue) return null;
    switch (issue.kind) {
        case 'domain':
            return <Translate id="builder.error.domain">Enter a domain backed by ACM in this region for the selected ingress add-ons. Check the matching deployment guide for DNS requirements.</Translate>;
        case 'basic':
            return <Translate id="builder.error.basic">Use a nonempty value with only letters, digits, dots, underscores, or hyphens.</Translate>;
        case 'required':
            return <Translate id="builder.error.required">A value is required.</Translate>;
        default:
            return <Translate id="builder.error.type" values={{type: issue.type}}>{'Enter a valid {type} value.'}</Translate>;
    }
}

export default function ClusterBuilder({catalog}) {
    const title = translate({id: 'builder.title', message: 'Cluster Builder'});
    const presets = useMemo(() => [...catalog.presets].sort((a, b) => {
        const rank = (preset) => highlighted.includes(preset.path) ? highlighted.indexOf(preset.path) : highlighted.length;
        return rank(a) - rank(b) || a.path.localeCompare(b.path);
    }), [catalog]);
    const [selected, setSelected] = useState(presets[0].path);
    const [changes, setChanges] = useState({});
    const [query, setQuery] = useState('');
    const [copyStatus, setCopyStatus] = useState('');
    const [existing, setExisting] = useState(false);
    const preset = presets.find(({path}) => path === selected);
    const {text, issues, publicIngress} = useMemo(() => buildBlueprint(catalog, preset, changes), [catalog, preset, changes]);
    const source = `${repository}/tree/${catalog.revision}`;
    const visible = catalog.variables.filter(({sensitive}) => !sensitive);
    const defaults = (variable) => initialValue(variable, preset);
    const editing = (name) => Object.hasOwn(changes, name);
    const set = (name, value) => {
        setCopyStatus('');
        setChanges((current) => ({...current, [name]: value}));
    };
    const reset = (name) => {
        setCopyStatus('');
        setChanges((current) => {
            const next = {...current};
            delete next[name];
            return next;
        });
    };
    const addon = ({name, type}) => type === 'bool' && name.startsWith('enable_') && !clusterFields.includes(name);
    const advanced = visible.filter((v) => !clusterFields.includes(v.name) && !mapControls.includes(v.name) && !addon(v));
    const filter = query.trim().toLowerCase();
    const filtered = advanced.filter(({name, description}) => `${name} ${description}`.toLowerCase().includes(filter));
    const field = (variable) => {
        const initial = defaults(variable);
        const edited = editing(variable.name);
        const value = edited ? changes[variable.name] : ['bool', 'string', 'number'].includes(variable.type) ? initial : JSON.stringify(initial, null, 2);
        return <VariableField key={variable.name} variable={variable} value={value} edited={edited} error={issueMessage(issues.find(({name}) => name === variable.name))} onChange={(next) => set(variable.name, next)} onReset={() => reset(variable.name)} />;
    };

    async function copy() {
        try {
            await navigator.clipboard.writeText(text);
            setCopyStatus('copied');
        } catch {
            setCopyStatus('failed');
        }
    }

    return (
        <Layout title={title} description={translate({id: 'builder.description', message: 'Customize AI on EKS infrastructure and export a Terraform blueprint.tfvars file.'})}>
            <main className={`container ${styles.page}`}>
                <header className={styles.header}>
                    <h1>{title}</h1>
                    <p><Translate id="builder.intro">Start with an existing AI on EKS blueprint, configure your cluster and add-ons, and export a Terraform variable file. Nothing is sent to AWS or deployed from this page.</Translate></p>
                </header>
                <fieldset className={styles.mode}>
                    <legend><Translate id="builder.workflow">Cluster workflow</Translate></legend>
                    <label><input type="radio" name="cluster-workflow" checked={!existing} onChange={() => setExisting(false)} /><Translate id="builder.workflow.new">Build a new cluster</Translate></label>
                    <label><input type="radio" name="cluster-workflow" checked={existing} onChange={() => setExisting(true)} /><Translate id="builder.workflow.existing">Update an existing cluster</Translate></label>
                </fieldset>
                {existing ? <ExistingCluster catalog={catalog} Field={VariableField} saveFile={saveFile} guard={guard} /> : (
                <div className={styles.workspace}>
                    <div>
                        <section className={styles.panel} aria-labelledby="builder-start-title">
                            <h2 id="builder-start-title"><Translate id="builder.start">1. Choose a starting blueprint</Translate></h2>
                            <label className={styles.selectLabel}>
                                <span><Translate id="builder.preset.label">Starting blueprint</Translate></span>
                                <select value={selected} onChange={(event) => {setSelected(event.target.value); setChanges({}); setCopyStatus('');}}>
                                    {presets.map(({path}) => <option value={path} key={path}>{presetLabel(path)}</option>)}
                                </select>
                            </label>
                            <p className={styles.help}><Translate id="builder.preset.hint">Switching blueprints resets edits. Only presets compatible with the shared Terraform base are listed.</Translate></p>
                            <Link to={`${repository}/blob/${catalog.revision}/${preset.path}/terraform/blueprint.tfvars`}><Translate id="builder.preset.source">View the original blueprint.tfvars</Translate></Link>
                        </section>
                        <section className={styles.panel} aria-labelledby="builder-settings-title">
                            <h2 id="builder-settings-title"><Translate id="builder.settings">2. Configure the cluster</Translate></h2>
                            <div className={styles.fields}>
                                {clusterFields.map((name) => visible.find((v) => v.name === name)).filter(Boolean).map(field)}
                            </div>
                        </section>
                        <section className={styles.panel} aria-labelledby="builder-addons-title">
                            <h2 id="builder-addons-title"><Translate id="builder.addons">3. Choose add-ons and compute</Translate></h2>
                            {visible.filter(({name}) => mapControls.includes(name)).map((variable) => (
                                <MapField key={variable.name} variable={variable} value={(editing(variable.name) ? JSON.parse(changes[variable.name]) : defaults(variable)) ?? {}} edited={editing(variable.name)} onChange={(value) => set(variable.name, value)} onReset={() => reset(variable.name)} />
                            ))}
                            <details className={styles.disclosure}>
                                <summary><Translate id="builder.addons.toggles">Optional components</Translate></summary>
                                <div className={styles.fields}>{visible.filter(addon).map(field)}</div>
                            </details>
                            <details className={styles.disclosure}>
                                <summary><Translate id="builder.advanced">Advanced Terraform variables</Translate></summary>
                                <label className={styles.selectLabel}>
                                    <span><Translate id="builder.filter">Filter variables</Translate></span>
                                    <input type="search" value={query} onChange={(event) => setQuery(event.target.value)} />
                                </label>
                                {filtered.length ? <div className={styles.fields}>{filtered.map(field)}</div> : <p><Translate id="builder.noResults">No matching variables.</Translate></p>}
                            </details>
                            <details className={styles.disclosure}>
                                <summary><Translate id="builder.modules">Terraform modules in the shared base</Translate></summary>
                                <p className={styles.help}><Translate id="builder.modules.hint">This is a source inventory, not a list of switches. Terraform decides which modules are used from the selected inputs.</Translate></p>
                                <ul className={styles.modules}>
                                    {catalog.modules.map((module) => <li key={module.name}><Link to={`${repository}/blob/${catalog.revision}/${module.file}`}><code>{module.name}</code></Link><span>{module.source}</span></li>)}
                                </ul>
                            </details>
                        </section>
                    </div>
                    <section className={styles.export} aria-labelledby="builder-export-title">
                        <h2 id="builder-export-title"><Translate id="builder.export">4. Export blueprint.tfvars</Translate></h2>
                        <p className={styles.help}><Translate id="builder.export.hint">The file includes the preset values and your overrides. Other inputs use Terraform defaults. Set credentials locally; the builder does not export sensitive inputs.</Translate></p>
                        {issues.length > 0 && <ul className={styles.error} aria-live="polite">{issues.map((issue) => <li key={`${issue.name}-${issue.kind}`}><a href={`#builder-${issue.name}`}><code>{issue.name}</code></a>: {issueMessage(issue)}</li>)}</ul>}
                        {publicIngress && <p className={styles.warning}><Translate id="builder.warning.public">The selected ingress allows public access. Restrict allowed_inbound_cidrs to your approved networks before deploying.</Translate></p>}
                        <label className={styles.selectLabel}>
                            <span><Translate id="builder.preview">Generated file preview</Translate></span>
                            <textarea className={styles.preview} value={text} readOnly spellCheck={false} rows={12} />
                        </label>
                        <div className={styles.actions}>
                            <button className="button button--primary" type="button" onClick={() => saveFile('setup-cluster.sh', setupScript(catalog.revision, text))} disabled={issues.length > 0}><Translate id="builder.setup.download">Download setup script</Translate></button>
                            <button className="button button--secondary" type="button" onClick={() => saveFile('blueprint.tfvars', text)} disabled={issues.length > 0}><Translate id="builder.download">Download blueprint.tfvars</Translate></button>
                            <button className="button button--secondary" type="button" onClick={copy} disabled={issues.length > 0}><Translate id="builder.copy">Copy</Translate></button>
                        </div>
                        {copyStatus && <p role="status">{copyStatus === 'copied' ? <Translate id="builder.copied">Copied.</Translate> : <Translate id="builder.copyFailed">Clipboard unavailable. Select and copy the preview instead.</Translate>}</p>}
                        <div className={styles.instructions}>
                            <p><Translate id="builder.setup.help">The setup script fetches the latest shared Terraform base from GitHub, writes your configured variables, and stops before deployment. It requires Git and a new destination directory.</Translate></p>
                            <pre><code>bash setup-cluster.sh ./my-cluster</code></pre>
                            <p><Translate id="builder.setup.pinned" values={{flag: <code>--pinned</code>}}>{'Pass {flag} before the directory to fetch the exact revision used to generate these inputs.'}</Translate></p>
                            <p><Translate id="builder.use" values={{path: <code>infra/custom/terraform/blueprint.tfvars</code>}}>{'In a matching checkout, save the file to {path}. Review the Terraform plan before applying. AWS permissions, capacity, and add-on prerequisites are checked at deployment, not here.'}</Translate></p>
                            <Link to={source}><Translate id="builder.revision" values={{ref: catalog.revision.slice(0, 12)}}>{'View the source checkout ({ref})'}</Translate></Link>
                            {' · '}
                            <Link to={`${source}/infra/custom`}><Translate id="builder.deployment">Open the custom deployment folder</Translate></Link>
                        </div>
                    </section>
                </div>
                )}
            </main>
        </Layout>
    );
}
