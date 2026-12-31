const {execFileSync} = require('node:child_process');
const {copyFileSync, existsSync, mkdirSync} = require('node:fs');
const path = require('node:path');

module.exports = function clusterBuilder(context) {
    const root = path.resolve(context.siteDir, '..');
    const scripts = path.join(context.siteDir, 'scripts/cluster-catalog');
    const assets = path.join(context.generatedFilesDir, 'cluster-builder-parser');
    return {
        name: 'cluster-builder',
        getPathsToWatch() {
            return [
                `${root}/infra/base/terraform/*.tf`,
                `${root}/infra/**/terraform/blueprint.tfvars`,
                `${scripts}/**/*.go`,
                `${scripts}/go.*`,
            ];
        },
        loadContent() {
            mkdirSync(assets, {recursive: true});
            execFileSync('go', ['build', '-mod=readonly', '-o', path.join(assets, 'inspect.wasm'), './inspect'], {
                cwd: scripts,
                env: {...process.env, GOOS: 'js', GOARCH: 'wasm'},
            });
            const goRoot = execFileSync('go', ['env', 'GOROOT'], {encoding: 'utf8'}).trim();
            const runtime = path.join(goRoot, 'lib/wasm/wasm_exec.js');
            copyFileSync(existsSync(runtime) ? runtime : path.join(goRoot, 'misc/wasm/wasm_exec.js'), path.join(assets, 'wasm_exec.js'));
            const catalog = execFileSync('go', ['run', '-mod=readonly', '.', root], {
                cwd: scripts,
                encoding: 'utf8',
            });
            return JSON.parse(catalog);
        },
        configureWebpack() {
            return {
                module: {rules: [{test: /inspect\.wasm$/, include: assets, type: 'asset/resource'}]},
            };
        },
        async contentLoaded({content, actions}) {
            const catalog = await actions.createData('catalog.json', content);
            actions.addRoute({
                path: `${context.baseUrl}cluster-builder`,
                component: '@site/src/components/ClusterBuilder/index.js',
                modules: {catalog},
                exact: true,
            });
        },
    };
};
