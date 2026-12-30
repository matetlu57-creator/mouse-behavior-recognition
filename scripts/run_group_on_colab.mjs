import https from 'node:https';
import path from 'node:path';
import { randomUUID } from 'node:crypto';
import {
  SPECS,
  createColabClient,
  formatSpecKey,
  isTransientOrTimeoutError,
  pickRuntime,
  pickSession,
} from 'file:///C:/Users/28361/.gemini/config/plugins/colab-train/tools/colab_client.mjs';

// Node 24 ignores `createConnection` when `agent: false` on https.request; wrap via a one-shot Agent.
const _origHttpsRequest = https.request;
https.request = function patchedHttpsRequest(opts, cb) {
  if (opts && typeof opts === 'object' && typeof opts.createConnection === 'function' && opts.agent === false) {
    const fn = opts.createConnection;
    const ag = new https.Agent({ keepAlive: false });
    ag.createConnection = fn;
    opts = { ...opts, agent: ag };
  }
  return _origHttpsRequest.call(this, opts, cb);
};

if (!process.env.NODE_USE_ENV_PROXY) process.env.NODE_USE_ENV_PROXY = '1';
if (!process.env.COLAB_PROJECT) process.env.COLAB_PROJECT = 'colab-train-matetlu57';
if (!process.env.CLOUDSDK_PYTHON) process.env.CLOUDSDK_PYTHON = 'D:\\Anaconda3\\python.exe';

const REPO = path.resolve('f:/deeplearn mouse');
const BUNDLE_LOCAL = path.join(REPO, 'runs/group_v2/colab_bundle.tar.gz');
const ARTIFACTS_LOCAL = path.join(REPO, 'runs/group_v2/group_v2_artifacts.tar.gz');

const client = createColabClient({
  quotaProject: process.env.COLAB_PROJECT || 'colab-train-matetlu57',
  gcloudCmd: process.env.GCLOUD_CMD,
});

function isRetryable(msg) {
  return (
    isTransientOrTimeoutError(msg) ||
    /SSL|MAC|DECRYPTION|aborted|ECONNRESET|socket/i.test(String(msg || ''))
  );
}

async function execStep(session, label, code) {
  console.log(`\n>>> [Colab Step: ${label}]`, new Date().toISOString());
  const execId = randomUUID();
  let execRes = null;
  for (let attempt = 0; attempt <= 12; attempt++) {
    try {
      execRes = await client.callTool('execute_code', { session, executionId: execId, code });
      break;
    } catch (err) {
      if (attempt < 12 && isRetryable(err.message)) {
        console.log(`Transient error on ${label} attempt ${attempt + 1} (${err.message}), reattaching...`);
        await new Promise((r) => setTimeout(r, 3000));
        continue;
      }
      throw err;
    }
  }
  const pRes = execRes?.structured || {};
  const stdout = pRes.stdout ?? execRes?.text ?? '';
  if (stdout) console.log(stdout);
  if (pRes.stderr) console.log('STDERR:', pRes.stderr);
  if (pRes.executionError || execRes?.isError) {
    throw new Error(`Colab error in ${label}: ${JSON.stringify(pRes.executionError || execRes?.text)}`);
  }
}

async function main() {
  const existing = await client.callTool('list_runtimes', {});
  console.log('Existing runtimes:', existing.text.slice(0, 400));

  const specsRes = await client.callTool('list_runtime_specs', {});
  const entries = Array.isArray(specsRes.structured?.runtimeSpecs) ? specsRes.structured.runtimeSpecs : [];
  const eligibleAliases = entries.filter((e) => e?.eligible !== false && e?.key).map((e) => formatSpecKey(e.key));
  console.log('Eligible aliases:', eligibleAliases.join(', '));

  const pref = ['gpu_t4', 'gpu_t4_highmem', 'gpu_a100', 'gpu_g4', 'gpu_l4'];
  const candidates = pref.filter((p) => eligibleAliases.includes(p));
  let runtime = null;
  let chosenAlias = null;
  const failures = [];
  for (const alias of candidates) {
    const matchEntry = entries.find((e) => e?.key && formatSpecKey(e.key) === alias);
    const runtimeSpec = matchEntry?.key || SPECS[alias];
    console.log('Trying spec:', alias);
    try {
      const rtRes = await client.callTool('create_runtime', {
        requestId: randomUUID(),
        runtime: { runtimeSpec },
      });
      const rt = pickRuntime(rtRes.text) || rtRes.structured?.name;
      if (rt && !rtRes.isError) {
        runtime = rt;
        chosenAlias = alias;
        break;
      }
      failures.push(`${alias}: ${rtRes.text.slice(0, 200)}`);
    } catch (err) {
      failures.push(`${alias}: ${err.message}`);
    }
  }
  if (!runtime) {
    throw new Error(`All Colab GPU specs failed create_runtime -> ${failures.join(' | ')}`);
  }
  console.log(`Created runtime (${chosenAlias}):`, runtime);

  let session = null;
  try {
    const up = await client.uploadFile(runtime, BUNDLE_LOCAL, 'colab_bundle.tar.gz');
    console.log('Uploaded bundle:', JSON.stringify(up));

    const sesRes = await client.callTool('create_session', { parent: runtime });
    session = pickSession(sesRes.text) || sesRes.structured?.name;
    if (!session) throw new Error(`Failed to create session: ${sesRes.text}`);
    console.log('Created session:', session);

    await execStep(session, '1_unpack_and_gpu_check', `
import os, sys, tarfile, torch
from pathlib import Path
work = Path('/content/work')
work.mkdir(parents=True, exist_ok=True)
with tarfile.open('/content/colab_bundle.tar.gz', 'r:gz') as tf:
    tf.extractall(work)
print('Unpacked to', work, '| torch:', torch.__version__, '| cuda:', torch.cuda.is_available(), '| gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none', flush=True)
`);

    const makeRunPy = (modelsArg, extraFlags = '', packAfter = false) => `
import os, subprocess, sys, tarfile
from pathlib import Path
env = os.environ.copy()
env['PYTHONPATH'] = '/content/work'
env['PYTHONUNBUFFERED'] = '1'
cmd = [
    sys.executable, '/content/work/scripts/train_group_benchmark.py',
    '--cache-dir', '/content/work/runs/group_v2/cache',
    '--out-dir', '/content/work/runs/group_v2',
    '--device', 'cuda',
    '--epochs', '50',
    '--batch-size', '32',
    '--seed', '42',
    '--models', ${modelsArg},
    ${extraFlags}
]
cmd = [c for c in cmd if c]
p = subprocess.run(cmd, env=env, cwd='/content/work', check=False)
if p.returncode != 0:
    raise RuntimeError(f'train failed: {p.returncode}')
${packAfter ? `
out_root = Path('/content/work/runs/group_v2')
art = Path('/content/group_v2_artifacts.tar.gz')
with tarfile.open(art, 'w:gz') as tf:
    tf.add(out_root / 'benchmark_summary.json', arcname='benchmark_summary.json')
    for ckpt in sorted(out_root.glob('*/seed_*.pt')):
        tf.add(ckpt, arcname=f'{ckpt.parent.name}/{ckpt.name}')
    for arr in sorted(out_root.glob('*/*.npy')):
        tf.add(arr, arcname=f'{arr.parent.name}/{arr.name}')
print('Packed:', art, art.stat().st_size, 'bytes', flush=True)
` : ''}
`;

    await execStep(session, '2_train_st_hypergraph', makeRunPy("'st_hypergraph_transformer'"));
    await execStep(session, '3_train_mstcn_hyperpool', makeRunPy("'mstcn_hyperpool'"));
    await execStep(session, '4_train_skeletr_and_pack', makeRunPy("'skeletr_long_window'", "'--finalize-ensemble'", true));

    const dl = await client.downloadFile(runtime, 'group_v2_artifacts.tar.gz', ARTIFACTS_LOCAL);
    console.log('Downloaded artifacts:', JSON.stringify(dl));
  } finally {
    if (session) {
      await client.callTool('delete_session', { name: session }).catch((e) => console.error('delete_session err:', e.message));
    }
    await client.callTool('delete_runtime', { name: runtime }).catch((e) => console.error('delete_runtime err:', e.message));
    const after = await client.callTool('list_runtimes', {}).catch((e) => ({ text: `err:${e.message}` }));
    console.log('Remaining runtimes after cleanup:', after.text);
  }
}

main().catch((err) => {
  console.error('FATAL:', err);
  process.exit(1);
});
