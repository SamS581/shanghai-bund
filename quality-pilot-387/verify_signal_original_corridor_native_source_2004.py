"""Verify recovered source archives using their original manifests. Enforce
exact role split against frozen poses before any training texture projection.
Training source and reserve source remain separate and unmodified."""
import json,zipfile,hashlib,io
from pathlib import Path
from PIL import Image
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');base=Path('restore/native-route');prep=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');P=json.loads(prep.read('poses.json'))['poses'];expected={r:{str(q['id']) for q in P if q['role']==r}for r in ('train','holdout')};found={k:set()for k in expected};counts=[]
for f in sorted(base.glob('Bund-Native-Route-*.zip')):
 z=zipfile.ZipFile(f);M=json.loads(z.read('manifest.json'));role=M['role'];assert role in found;checked=0
 for q in M['images']:
  id=str(q['id']);assert q['role']==role and id in expected[role] and id not in found[role];b=z.read(id+'.jpg');assert len(b)==q['bytes'] and hashlib.sha256(b).hexdigest()==q['sha256'];im=Image.open(io.BytesIO(b));assert im.size==(7680,3840);found[role].add(id);checked+=1
 counts.append(dict(name=f.name,role=role,verifiedImages=checked,archiveBytes=f.stat().st_size,archiveSHA256=hashlib.sha256(f.read_bytes()).hexdigest()))
assert all(found[r]==expected[r]for r in found) and not(found['train']&found['holdout'])
out=dict(trainingCount=len(found['train']),heldoutCount=len(found['holdout']),width=7680,height=3840,roleDisjoint=True,manifestsMatch=True,archives=counts,limits='Source photo archive validation only. Role split enforced; original files retained unchanged.')
(R/'original-corridor-native-source-verified-private.json').write_text(json.dumps(out,indent=2));print({k:v for k,v in out.items()if k!='archives'})
