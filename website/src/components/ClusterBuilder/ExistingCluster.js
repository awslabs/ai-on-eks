import React, {useMemo, useRef, useState} from 'react';
import Translate from '@docusaurus/Translate';
import {createUpdate, encodeInput, updateBlueprint} from './update.mjs';
import styles from './styles.module.css';

const prerequisites = ['acm_certificate_domain', 'allowed_inbound_cidrs'];
const revisionPattern = /^# Source revision: ([0-9a-f]{40})(?:\r)?$/m;

export default function ExistingCluster({catalog, Field, saveFile, guard}) {
    const [files, setFiles] = useState({});
    const [busy, setBusy] = useState(false);
    const [problem, setProblem] = useState('');
    const [mode, setMode] = useState('addons');
    const [revision, setRevision] = useState('');
    const [changes, setChanges] = useState({});
    const [added, setAdded] = useState({});
    const [query, setQuery] = useState('');
    const pending = useRef(0);
    const [useSiteDefaults, setUseSiteDefaults] = useState(false);
    const blueprint = files.blueprint;
    const defaults = files.defaults;
    const model = useMemo(() => blueprint && createUpdate(catalog, blueprint.source, blueprint.entries, useSiteDefaults, defaults?.entries), [catalog, blueprint, useSiteDefaults, defaults]);
    const update = useMemo(() => model && updateBlueprint(model, mode, changes, added), [model, mode, changes, added]);
    const filter = query.trim().toLowerCase();
    const enabled = update && update.diff.length > 0 && update.errors.length === 0 && !busy;

    function clearEdits() {
        setChanges({});
        setAdded({});
        setProblem('');
    }

    async function load(file, key) {
        const token = ++pending.current;
        clearEdits();
        setUseSiteDefaults(false);
        setFiles((current) => ({...current, [key]: undefined}));
        if (key === 'blueprint') setRevision('');
        setBusy(Boolean(file));
        if (!file) return;
        try {
            if (file.size > 1024 * 1024) throw new Error('Input file exceeds 1 MiB.');
            const {inspectFile} = await import('./inspect');
            const input = await inspectFile(file, key === 'defaults');
            if (token !== pending.current) return;
            setFiles((current) => ({...current, [key]: input}));
            if (key === 'blueprint') setRevision(input.source.match(revisionPattern)?.[1] ?? '');
        } catch (error) {
            if (token === pending.current) setProblem(error.message);
        } finally {
            if (token === pending.current) setBusy(false);
        }
    }

    function edit(name, value) {
        setProblem('');
        setChanges((current) => ({...current, [name]: value}));
    }

    function reset(name) {
        setChanges((current) => {
            const next = {...current};
            delete next[name];
            return next;
        });
    }

    async function download() {
        try {
            const {validateFile} = await import('./inspect');
            await validateFile(update.text);
            saveFile('blueprint.updated.tfvars', update.text);
        } catch (error) {
            setProblem(error.message);
        }
    }

    function field(variable) {
        const name = variable.name;
        const current = model.value(variable);
        const edited = Object.hasOwn(changes, name);
        return <Field key={name} variable={variable} value={edited ? changes[name] : encodeInput(current, variable.type)} edited={edited}
            error={update.errors.includes(name) && <Translate id="builder.update.invalid">Enter a valid value for this input.</Translate>}
            onChange={(value) => edit(name, value)} onReset={() => reset(name)} />;
    }

    return (
        <div className={styles.workspace}>
            <div>
                <section className={styles.panel} aria-labelledby="builder-import-title">
                    <h2 id="builder-import-title"><Translate id="builder.update.import">Import deployed inputs</Translate></h2>
                    <p><Translate id="builder.update.local">Files stay in this browser. Use the Terraform revision, backend, workspace, and inputs already deployed. Do not use the new-cluster setup script for an update.</Translate></p>
                    <div className={styles.fields}>
                        <label className={styles.selectLabel}>
                            <span><Translate id="builder.update.blueprint">Existing blueprint.tfvars</Translate></span>
                            <input type="file" accept=".tfvars" disabled={busy} onChange={(event) => load(event.target.files[0], 'blueprint')} />
                        </label>
                        <label className={styles.selectLabel}>
                            <span><Translate id="builder.update.defaults">Deployed variables.tf (optional)</Translate></span>
                            <input type="file" accept=".tf" disabled={busy} onChange={(event) => load(event.target.files[0], 'defaults')} />
                        </label>
                    </div>
                    <p className={styles.help}><Translate id="builder.update.defaultsHint">Import variables.tf from the deployed root to edit inputs absent from the blueprint. A source revision stamped by the builder is not proof of what was deployed.</Translate></p>
                    {blueprint && <p className={styles.help}><Translate id="builder.update.revision" values={{ref: <code>{revision || '—'}</code>}}>{'Revision recorded in the source file: {ref}. Confirm it against the deployed checkout.'}</Translate></p>}
                    {blueprint && !defaults && revision === catalog.revision && <label className={styles.confirmDefaults}>
                        <input type="checkbox" checked={useSiteDefaults} onChange={(event) => {clearEdits(); setUseSiteDefaults(event.target.checked);}} />
                        <Translate id="builder.update.confirmDefaults">I confirmed the deployed Terraform source matches this site’s revision. Use its defaults for inputs not set in my file.</Translate>
                    </label>}
                    {busy && <p role="status"><Translate id="builder.update.loading">Reading Terraform inputs…</Translate></p>}
                    {problem && <p role="alert" className={styles.error}>{problem}</p>}
                </section>
                {model && <section className={styles.panel} aria-labelledby="builder-update-title">
                    <h2 id="builder-update-title"><Translate id="builder.update.edit">Edit imported inputs</Translate></h2>
                    <label className={styles.selectLabel}>
                        <span><Translate id="builder.update.mode">Edit mode</Translate></span>
                        <select value={mode} onChange={(event) => {setMode(event.target.value); clearEdits();}}>
                            <option value="addons"><Translate id="builder.update.addonsOnly">Add-ons only</Translate></option>
                            <option value="edit"><Translate id="builder.update.all">Edit variables</Translate></option>
                        </select>
                    </label>
                    <p className={styles.help}>{mode === 'addons'
                        ? <Translate id="builder.update.addonsHint">Enable supported add-ons without disabling existing ones. Cluster identity, networking, and compute stay locked. Ingress prerequisites are shown only when needed.</Translate>
                        : <Translate id="builder.update.editHint">This mode permits infrastructure changes. Review the input diff and full Terraform plan before applying.</Translate>}</p>
                    {mode === 'edit' && <label className={styles.selectLabel}>
                        <span><Translate id="builder.filter">Filter variables</Translate></span>
                        <input type="search" value={query} onChange={(event) => setQuery(event.target.value)} />
                    </label>}
                    {mode === 'addons' && model.managedKeys.length > 0 && <fieldset className={styles.map}>
                        <legend><Translate id="builder.eksAddons">EKS managed add-ons</Translate></legend>
                        <div className={styles.checks}>
                            {model.managedKeys.map((name) => {
                                const on = model.value(model.addons)[name] === true;
                                return <label key={name}><input type="checkbox" checked={on || Boolean(added[name])} disabled={on}
                                    onChange={(event) => setAdded({...added, [name]: event.target.checked})} /><code>{name}</code></label>;
                            })}
                        </div>
                    </fieldset>}
                    <div className={styles.fields}>
                        {model.variables.filter((v) => model.canEdit(v, mode) && (mode === 'edit'
                            ? `${v.name} ${v.description}`.toLowerCase().includes(filter)
                            : prerequisites.includes(v.name) ? update.changesDomain : model.value(v) !== true)).map(field)}
                    </div>
                    {mode === 'addons' && !model.managedKeys.length && !model.variables.some((v) => model.canEdit(v, mode) && !prerequisites.includes(v.name) && model.value(v) !== true)
                        && <p><Translate id="builder.update.noAddons">No supported add-ons can be enabled from these inputs. Import the deployed variables.tf if defaults are missing.</Translate></p>}
                    <p className={styles.help}><Translate id="builder.update.preserve">Untouched assignments and comments stay in the file. Unknown, sensitive, and non-literal values are not editable here. The updated file can still contain secrets from the original; do not share it.</Translate></p>
                </section>}
            </div>
            {model && <section className={styles.export} aria-labelledby="builder-update-export-title">
                <h2 id="builder-update-export-title"><Translate id="builder.update.review">Review changes</Translate></h2>
                {update.diff.length ? <ul className={styles.diff}>
                    {update.diff.map(({name, before, after}) => <li key={name}>
                        <strong><code>{name}</code></strong>
                        {before !== undefined && <del>{before}</del>}
                        <ins>{after}</ins>
                    </li>)}
                </ul> : <p><Translate id="builder.update.noChanges">No changes to export.</Translate></p>}
                {update.errors.length > 0 && <p role="alert" className={styles.error}><Translate id="builder.update.fix">Check the highlighted inputs before downloading.</Translate></p>}
                <div className={styles.actions}>
                    <button type="button" className="button button--primary" disabled={!enabled} onClick={download}><Translate id="builder.update.download">Download updated blueprint</Translate></button>
                    {mode === 'addons' && <button type="button" className="button button--secondary" onClick={() => saveFile('guard-addon-plan.sh', guard)}><Translate id="builder.update.guard">Download plan guard</Translate></button>}
                </div>
                <div className={styles.instructions}>
                    {mode === 'addons' ? <>
                        <p><Translate id="builder.update.plan">Run from the existing initialized Terraform root, and pass any other variable files in their original order. The guard rejects deletes and replacements. Review any in-place updates and apply only the saved plan.</Translate></p>
                        <pre><code>{'bash guard-addon-plan.sh -- reviewed.tfplan -var-file=../blueprint.updated.tfvars'}</code></pre>
                    </> : <p><Translate id="builder.update.standardPlan">Use the updated file in place of the original variable file when generating a plan from the existing Terraform root. Keep all other inputs and their precedence unchanged.</Translate></p>}
                </div>
            </section>}
        </div>
    );
}
