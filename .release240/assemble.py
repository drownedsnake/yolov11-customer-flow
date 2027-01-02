"""Assemble the exact, tested Flow26 2.4.0 release from its immutable inputs."""
import hashlib
from pathlib import Path
import sys
import subprocess
import zlib
import onnx
sys.path.insert(0, str(Path.cwd()))
import prepare_alternates as alt
from windows.build_update import make_payload, base_payload, verify_icon, sha

HERE = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]).resolve()
OUT.mkdir(exist_ok=True, parents=True)
BASE = OUT / '2.3.3.exe'
EXPECTED = 'ef75f2fcdbd389a14a2a019f2a33ab4c13d8212694c812ff6c7065dea63dce9b'
def fetch(url, path):
    if not path.exists():
        subprocess.run(['curl','--retry','3','--max-time','240','-fsSL','--proto','=https',url,'-o',str(path)],check=True)
    return path

fetch('https://github.com/drownedsnake/yolov11-customer-flow/releases/download/flow26-v2.3.3/Flow26-Setup.exe', BASE)
_, trusted = base_payload(BASE)
alt.HERE.mkdir(exist_ok=True)
(alt.HERE / 'orientation.onnx').write_bytes(trusted['Flow26/models/orientation.onnx'])
alt.export_balanced()
alt.convert(alt.source('xml',fetch(alt.URL+'.xml', OUT/'0238.xml')),
            alt.source('bin',fetch(alt.URL+'.bin', OUT/'0238.bin')),alt.HERE/'person-attributes-0238.onnx')
alt.export_yolo(fetch(alt.YOLO,OUT/'yolo26s.pt'))
# Preserve the timestamp recorded by the original ONNX exporter.
p = alt.HERE / 'yolo26s.onnx'
det = onnx.load(p)
for field in det.metadata_props:
    if field.key == 'date':
        field.value = '2027-01-02T01:21:09.516837+00:00'
onnx.save(det,p)
bridge=OUT/'Flow26.bridge'
make_payload(BASE,bridge)
data=bridge.read_bytes()
print('Payload SHA-256',sha(data))
if sha(data)!='7b4b3b2ac233992757175c66294a1a530b11ff2d444f3e65765385670d83c23f':
    raise ValueError('Refusing to publish a different payload')
# Keep the compiled .NET launcher, assembly identifiers, icon and version intact.
shell=zlib.decompress((HERE/'installer-envelope.zlib').read_bytes())
installer=shell[:9556]+data+shell[9556:]
verify_icon(installer,Path('windows/Flow26.ico').read_bytes(),'Flow26-Setup.exe')
if len(installer)!=128329216 or sha(installer)!=EXPECTED:
    raise ValueError('The installer differs from the tested original')
dist=OUT/'distribution'
dist.mkdir()
(dist/'Flow26-Setup.exe').write_bytes(installer)
(dist/'SHA256SUMS.txt').write_text(EXPECTED+'  Flow26-Setup.exe\n',encoding='ascii')
print('Release assets verified',EXPECTED)
