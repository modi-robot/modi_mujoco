#!/usr/bin/env python3
"""Build one offline HTML page with Python's standard library. Never run npm scripts."""
import argparse
from base64 import b64encode
import gzip
import hashlib
import html
from io import BytesIO
import json
from pathlib import Path
import tarfile
import urllib.request
import xml.etree.ElementTree as ET
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ASSETS = ROOT / 'assets'
PINNED = {
    # The npm archive omits the core's third-party notices. Read just that text
    # from the same release's wheel. No binaries from it are run or distributed.
    'mj-notices.whl': (
        'https://files.pythonhosted.org/packages/15/3c/00c2ec0bdf2d19e408784d8afa044d05e3c3e5250e379d47ec60e829077a/'
        'mujoco_core-4.1.0-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl',
        'bd020e033ab0679caff92e2776a906ef27b5f0bf729377a56089a7548aef7710'),
    'mj.tgz': (
        'https://registry.npmjs.org/@mujoco/mujoco/-/mujoco-4.1.0.tgz',
        'd312a6de29c529eb8a928f487e670346abee6e1dcd632bd3e9765b559eabc900'),
    'three.tgz': (
        'https://registry.npmjs.org/three/-/three-0.187.0.tgz',
        'ff540832ded0cfe919764d24a3d88f3e2a05f23303f876423e4f893841e90728'),
    'MJLICENSE': (
        'https://raw.githubusercontent.com/google-deepmind/mujoco/4.1.0/LICENSE',
        'cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30'),
}


def dependency(cache, name, offline):
    url, digest = PINNED[name]
    path = cache / name
    if path.is_file():
        data = path.read_bytes()
    else:
        if offline:
            raise FileNotFoundError(f'Missing offline dependency: {path}')
        print('Downloading', url)
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f'SHA-256 mismatch for {name}')
    if not path.exists():
        path.write_bytes(data)
    return data


def packed(data):
    return b64encode(gzip.compress(data, compresslevel=6, mtime=0)).decode('ascii')


def model_files():
    source = (ASSETS / 'robot.xml').read_text(encoding='utf-8')
    # All VFS paths share one logical root, with no host paths or network lookups.
    source = source.replace('../assets/components/', 'components/')
    files = {'robot.xml': source.encode()}
    for node in ET.fromstring(source).iter():
        if 'file' not in node.attrib:
            continue
        path = (ASSETS / node.attrib['file']).resolve()
        files[path.relative_to(ASSETS).as_posix()] = path.read_bytes()
    return {name: packed(content) for name, content in files.items()}


def build(cache, out, offline):
    cache.mkdir(exist_ok=True, parents=True)
    deps = {name: dependency(cache, name, offline) for name in PINNED}
    with zipfile.ZipFile(BytesIO(deps['mj-notices.whl'])) as wheel:
        third_party = wheel.read('mujoco_core-4.1.0.dist-info/licenses/LICENSES_THIRD_PARTY.md')
    with tarfile.open(fileobj=BytesIO(deps['mj.tgz'])) as mj, \
            tarfile.open(fileobj=BytesIO(deps['three.tgz'])) as three:
        modules = {
            'mujoco': mj.extractfile('package/mujoco.js').read(),
            'three/core': three.extractfile('package/build/three.core.js').read(),
            'three': three.extractfile('package/build/three.module.js').read().replace(
                b"'./three.core.js'", b"'three/core'"),
            'orbit': three.extractfile('package/examples/jsm/controls/OrbitControls.js').read(),
        }
        payload = {'wasm': packed(mj.extractfile('package/mujoco.wasm').read()), 'vfs': model_files()}
        notices = [
            (ROOT / 'NOTICE').read_text(encoding='utf-8'),
            'CoArm7 / Apache-2.0', (ROOT / 'LICENSE').read_text(encoding='utf-8'),
            '@mujoco/mujoco 4.1.0 · Google DeepMind · Apache-2.0',
            PINNED['mj.tgz'][0], deps['MJLICENSE'].decode(),
            'Three.js 0.187.0 · MIT · three.module.js imports three/core via the import map.',
            PINNED['three.tgz'][0], three.extractfile('package/LICENSE').read().decode(),
            'MuJoCo Core 4.1.0 · supplementary third-party notices', third_party.decode(),
        ]
    imports = {key: 'data:text/javascript;base64,' + b64encode(code).decode('ascii')
               for key, code in modules.items()}
    template = (HERE / 'index.html').read_text(encoding='utf-8')
    values = {
        'CSS': (HERE / 'style.css').read_text(encoding='utf-8'),
        'JS': '\n'.join((HERE / name).read_text(encoding='utf-8')
                       for name in ('physics.js', 'view.js', 'app.js')),
        'NOTICES': html.escape('\n\n'.join(notices)),
        'IMPORTMAP': json.dumps({'imports': imports}),
        'PAYLOAD': json.dumps(payload, separators=(',', ':')),
    }
    for key, value in values.items():
        token = f'<!--{key}-->'
        if template.count(token) != 1:
            raise ValueError(token)
        template = template.replace(token, value)
    if out.resolve() == HERE:
        raise ValueError('Output must not overwrite the source template')
    out.mkdir(exist_ok=True, parents=True)
    output = out / 'index.html'
    output.write_text(template, encoding='utf-8')
    print(f'{output}  {output.stat().st_size / 1024**2:.1f} MiB')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=HERE / '.cache')
    parser.add_argument('--out', type=Path, default=HERE / 'dist')
    parser.add_argument('--offline', action='store_true', help='Use verified cache only')
    options = parser.parse_args()
    build(options.cache, options.out, options.offline)
