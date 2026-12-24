"""Make small day material update from exact verified v0.292.
No new copyrighted source files or private imagery; selected actual GPU-tested
ground tint only. Other 1,182 referenced file hashes must match v292 exactly."""
import argparse,json,hashlib,zipfile
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('base',type=Path);p.add_argument('candidate',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
old=json.load(open(a.base/'exact-update-sha256.json'));manifest=json.load(open(a.candidate));base=json.load(open(a.base/'Full-scene/scene-manifest.json'));assert len(old)==1183
# Verify candidate differs by only intended day-ground appearance evidence.
compare=json.loads(json.dumps(manifest));compare['lightingVariants']['day']['groundTint']=base['lightingVariants']['day']['groundTint'];compare['lightingVariants']['day'].pop('groundTintEvidence',None);assert compare==base
for f,h in old.items():assert hashlib.sha256((a.base/f).read_bytes()).hexdigest()==h,f
manifest['version']='0.307';manifest['lightingVariants']['day']['groundTintEvidence']['candidate']=False;manifest['lightingVariants']['day']['groundTintEvidence']['validation']='4 independent day ground-mask actual WebGL views improved; dusk/night byte-identical. Extrapolated across coherent granite material.'
buf=json.dumps(manifest,separators=(',',':')).encode();old['Full-scene/scene-manifest.json']=hashlib.sha256(buf).hexdigest();readme='Shanghai Bund v0.307 incremental update for v0.292\n\nExtract into the SAME folder where v0.292 is installed. Merge Full-scene and replace scene-manifest.json and exact-update-sha256.json. Open Bund-quality-viewer.html as before.\n\nThis update changes only daylight pavement color based on independently evaluated actual 2025 photography. Dusk/night and all other geometry are unchanged. The result remains a reconstruction preview, not full lifelike quality.\n'
z=a.out/'Bund-v0.307-Update-for-v0.292.zip'
with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as f:
 f.writestr('Full-scene/scene-manifest.json',buf);f.writestr('exact-update-sha256.json',json.dumps(old,indent=2));f.writestr('README-UPDATE.txt',readme)
with zipfile.ZipFile(z) as f:assert f.testzip() is None;assert hashlib.sha256(f.read('Full-scene/scene-manifest.json')).hexdigest()==old['Full-scene/scene-manifest.json']
r={'version':'0.307','filesVerified':len(old),'changedReferencedFiles':1,'previousVersion':'0.292','newGroundTint':manifest['lightingVariants']['day']['groundTint'],'archiveBytes':z.stat().st_size,'archiveSHA256':hashlib.sha256(z.read_bytes()).hexdigest(),'manifestSHA256':old['Full-scene/scene-manifest.json'],'limits':'Exact tested visual settings from WebGL day material trial. Version metadata only differs additionally. Use on top of v0.292.'};(a.out/'report.json').write_text(json.dumps(r,indent=2));print(r)
