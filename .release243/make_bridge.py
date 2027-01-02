"""Reproduce the vetted Flow26 2.4.3 release using only pinned upstream inputs."""
from pathlib import Path
import hashlib, io, os, subprocess, sys, zipfile
sys.path.insert(0, str(Path.cwd()))
from windows.build_update import make_payload, sha, MODELS, BALANCED
from windows.count_runtime import URL, SHA, SIZE
out = Path(sys.argv[1]).resolve()
out.mkdir(exist_ok=True, parents=True)
Path('models').mkdir(exist_ok=True)
def fetch(url, filename, expected):
    path = out / filename
    if not path.exists():
        subprocess.run(['curl','--retry','4','--max-time','300','-fsSL','--proto','=https',url,'-o',str(path)],check=True)
    with path.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest() != expected:
            raise ValueError('Wrong SHA-256 for '+path.name)
    return path

def setup(version,expected):
    return fetch('https://github.com/drownedsnake/yolov11-customer-flow/releases/download/flow26-v'+version+'/Flow26-Setup.exe',version+'.exe',expected)
base=setup('2.3.3','ba0245b60af01e0cd7e43602a5387ebcabc00b5539f414704810023bdabbbb9b')
raw=setup('2.4.2','c629e8d158c7d8a3a1dff52d62f04be55244ac655820451aa3e733fb9d5400e1').read_bytes()
start=raw.index(b'PK\x03\x04')
packed=raw[start:start+int.from_bytes(raw[start-4:start],'little')]
del raw
if sha(packed)!='e3289df0630479a369444b1672247e7989de38c5b6dd6a393252c687a6f1dfa7':
    raise ValueError('Invalid previous payload')
with zipfile.ZipFile(io.BytesIO(packed)) as z:
    for name in (*MODELS, BALANCED):
        data=z.read('Flow26/'+name)
        if Path(name).exists():
            if Path(name).read_bytes()!=data: raise ValueError('Model mismatch: '+name)
        else:
            Path(name).write_bytes(data)
del packed,data
os.environ['FLOW26_COUNT_WHEEL']=str(fetch(URL,'ort.whl',SHA))
bridge=out/'Flow26.bridge'
make_payload(base,bridge)
with bridge.open('rb') as f:
    digest=hashlib.file_digest(f,'sha256').hexdigest()
print('Payload SHA-256',digest,flush=True)
if digest!=os.environ.get('BRIDGE'):
    raise ValueError('Unexpected build')
