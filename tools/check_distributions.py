"""Build both package formats and exercise each outside the checkout in a fresh venv."""
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parents[1]
SMOKE = """
from importlib.metadata import version
from pathlib import Path
import sys
import gridtherm
from gridtherm.cigre_gt227 import inputs
from gridtherm.cigre_gt228 import replay_mpc
from gridtherm.thermal_gt226 import experiment_inputs
if version('gridtherm') != '0.9.1' or Path(sys.prefix) not in Path(gridtherm.__file__).resolve().parents:
    raise RuntimeError('unexpected distribution or import location')
d,g,t,a = inputs('hot','none',hours=8)[:4]
rows = replay_mpc(d,g,t,a,experiment_inputs(45800,'stress',8,0),'adaptive',warm=0)
if len(rows)!=8 or any(r['over_margin'] or r['over'] for r in rows):
    raise RuntimeError('short replay failed')
print('PASS', version('gridtherm'), len(rows), 'hours')
"""


def main():
    env = {k:v for k,v in os.environ.items() if k not in ('PYTHONPATH','PYTHONHOME')}
    env.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    with TemporaryDirectory() as td:
        root = Path(td)
        dist = root/'dist'
        def run(*cmd):
            subprocess.run(cmd, check=True, cwd=root, env=env)
        run(sys.executable, '-m', 'build', '--outdir', str(dist), str(ROOT))
        for pattern in ('*.whl','*.tar.gz'):
            artifact, = dist.glob(pattern)
            target = root/('wheel' if pattern.endswith('whl') else 'source')
            venv.create(target, with_pip=True)
            python = str(target/('Scripts/python.exe' if os.name=='nt' else 'bin/python'))
            run(python, '-m','pip','install',str(artifact))
            run(python, '-m','pip','check')
            run(python, '-I','-c',SMOKE)
            run(python, '-m','pip','freeze')


if __name__ == '__main__':
    main()
