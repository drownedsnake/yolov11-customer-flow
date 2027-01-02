"""Rebuild the candidate from pinned release assets without reading user data."""
import io
import os
from pathlib import Path
import subprocess
import sys
import zipfile
sys.path.insert(0, str(Path.cwd()))
from windows.build_update import make_payload, sha
out = Path(sys.argv[1]).resolve()
out.mkdir(exist_ok=True, parents=True)
models = Path('models')
models.mkdir(exist_ok=True)
def fetch(url, path, expected):
    if not path.exists():
        subprocess.run(['curl','--retry','4','--max-time','240','-fsSL','--proto','=https',url,'-o',str(path)],check=True)
    if sha(path.read_bytes()) != expected:
        raise ValueError('Wrong SHA-256 for '+path.name)
    return path

def setup(version,expected):
    return fetch('https://github.com/drownedsnake/yolov11-customer-flow/releases/download/flow26-v'+version+'/Flow26-Setup.exe',out/(version+'.exe'),expected)
base=setup('2.3.3','ba0245b60af01e0cd7e43602a5387ebcabc00b5539f414704810023bdabbbb9b')
raw=setup('2.4.0','ee6c8db659399881f81d0b98e22c5414334f94b13af2a99b0416b51eaee92b68').read_bytes()
start=raw.index(b'PK\x03\x04')
packed=raw[start:start+int.from_bytes(raw[start-4:start],'little')]
if sha(packed)!='67ed84b0a7830707de87d6e8992f3e6c3769147c855d5ad787528dec1c744787':
    raise ValueError('Invalid verified setup')
with zipfile.ZipFile(io.BytesIO(packed)) as z:
    for name in ['yolo26s.onnx','attributes-balanced.onnx','person-attributes-0238.onnx']:
        (models/name).write_bytes(z.read('Flow26/models/'+name))
fetch('https://huggingface.co/senty-au/selfie_multiclass_256x256-ONNX/resolve/6db8421a7150ac20558f2c24675078eb3a1a04d0/onnx/model.onnx',models/'parts.onnx','35ec1ecd9ee7f85073c99c00020b7f6751b69506eeacf683bc8665f6117f85b0')
bridge=out/'Flow26.bridge'
make_payload(base,bridge)
digest=sha(bridge.read_bytes())
print('Payload SHA-256',digest)
if digest!=os.environ['BRIDGE']:
    raise ValueError('Unexpected build')
