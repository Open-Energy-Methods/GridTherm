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
if version('gridtherm') != '1.0.0rc1' or Path(sys.prefix) not in Path(gridtherm.__file__).resolve().parents:
    raise RuntimeError('unexpected distribution or import location')
from gridtherm.workflow import Scenario, replay, export, audit

result = replay(Scenario(hours=4, warmup=1, outage="T1"), "adaptive")
export(result, "run.json")
assert audit("run.json")
print(result["ens_mwh"], result["shortage_hours"])
if len(result["rows"]) != 4 or result["ens_mwh"] <= 0:
    raise RuntimeError("unexpected short replay")
Path("run.json").unlink()
print("PASS", version("gridtherm"), "replay and audit")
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
