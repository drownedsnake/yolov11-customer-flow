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
raw=setup('2.4.1','7af0c90a8843c09476ef4ce1f80a852a67a1247287bba97d1cc5a1988569b6b2').read_bytes()
start=raw.index(b'PK\x03\x04')
packed=raw[start:start+int.from_bytes(raw[start-4:start],'little')]
if sha(packed)!='01a327f141a03bf3918788ebdc6c01a8a785e4e73c3e931b0af46bff3a20c04c':
    raise ValueError('Invalid verified setup')
with zipfile.ZipFile(io.BytesIO(packed)) as z:
    for name in ['parts.onnx','yolo26s.onnx','attributes-balanced.onnx','person-attributes-0238.onnx']:
        (models/name).write_bytes(z.read('Flow26/models/'+name))
import prepare_alternates as prep
prep.export_outline()
print('Instance segmentation:',sha((models/'outline.onnx').read_bytes()),flush=True)
fetch('https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/6b7c523703ae26e39be4b03774966f8571c7f523/onnx/vision_model_quantized.onnx',models/'retail-vision.onnx','583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299')
bridge=out/'Flow26.bridge'
make_payload(base,bridge)
digest=sha(bridge.read_bytes())
print('Payload SHA-256',digest)
if digest!=os.environ['BRIDGE']:
    raise ValueError('Unexpected build')
