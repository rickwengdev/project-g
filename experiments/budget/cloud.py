"""Re-use the verified public training pack in an isolated, bounded GPU session."""
import json
import os
import subprocess
import time
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from experiments.colab.controlled_run import invoke
from experiments.robust.data import digest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / 'data/budget'
OUT = ROOT.parents[1] / 'reports/budget'


def build(folder):
    base = ROOT.parent / "colab/job.zip"
    if digest(base) != json.loads((OUT.parent / 'colab/graph.json').read_text())['bundle_sha256']:
        raise ValueError("Unverified training pack")
    packet = folder/'job.zip'
    with ZipFile(base) as old, ZipFile(packet, 'w', ZIP_DEFLATED) as z:
        assert set(old.namelist()) == {'graph.py','train.py','inputs.json','head.npz'}
        for k in old.namelist():
            buf = old.read(k)
            if k == 'graph.py':
                marker = b'            graph[out] = y'
                assert buf.count(marker) == 1
                buf = buf.replace(marker,marker+b'\n            if out in self.watch:\n                self.maps[self.watch[out]] = y')
            z.writestr(k,buf)
        z.write(HERE/'compact.py','compact.py')
    body = (HERE.parent/'colab/remote.py').read_text().replace('"head.npz"}','"head.npz", "compact.py"}')
    body = body[:body.index("command = [")]+'command = [sys.executable, "-u", "compact.py"]\n'+body[body.index("with subprocess.Popen("):]
    script = folder/'remote.py'
    script.write_text(body)
    return packet,script


def launch():
    name = f'g-compact-{int(time.time())}'
    workspace = ROOT/name
    workspace.mkdir(mode=0o700)
    packet,script = build(workspace)
    os.environ.update(COLAB_CLI_ASSIGN_RETRIES="0",COLAB_CLI_REQUEST_TIMEOUT="100")
    with (workspace/'before.txt').open('w') as f:
        invoke("usage", stdout=f)
    if "Active assignments: 0" not in (workspace/'before.txt').read_text():
        raise RuntimeError("Another runtime active")
    invoke("new", "--gpu","T4","-s",name)
    try:
        (ROOT/'latest').write_text(name+'\n')
        invoke("upload","-s",name,packet,"job.zip")
        invoke("exec","-s",name,"-f",script,"--timeout","1380",timeout=1440)
        for key in ['result.json','student.onnx']:
            target = workspace/key
            for t in range(3):
                try:
                    invoke("download","-s",name,"projectg/"+key,target,timeout=300)
                    if key == 'result.json':
                        meta = json.loads(target.read_text())
                        if meta['steps']!=512 or meta['examples']!=2048:
                            raise ValueError("Incomplete training")
                    elif digest(target)!=meta['onnx_sha256']:
                        raise ValueError("Invalid model")
                    break
                except (ValueError,subprocess.SubprocessError):
                    if t==2:
                        raise
                    time.sleep(3)
        (ROOT/'compact').mkdir(exist_ok=True)
        (ROOT/'compact/candidate.onnx').write_bytes(target.read_bytes())
        meta['bundle_sha256'] = digest(packet)
        (OUT/'compact.json').write_text(json.dumps(meta,indent=2)+'\n')
    finally:
        for t in range(3):
            try:
                invoke("stop","-s",name)
                break
            except subprocess.SubprocessError:
                if t==2:
                    raise
                time.sleep(3)
        with (workspace/'after.txt').open('w') as f:
            invoke("usage", stdout=f)
        print((workspace/'after.txt').read_text(),flush=True)


if __name__ == '__main__':
    launch()
