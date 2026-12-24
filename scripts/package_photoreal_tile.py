"""Package a previously exported native-resolution COLMAP tile for GPU/CPU training.
Budget seed geometry without any holdout access. Separate camera-only evaluation set.
"""
import argparse,hashlib,json,struct,zipfile,shutil
from pathlib import Path
from budget_photoreal_seeds import run as budget_seeds
from prepare_brush_pilot import stage
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def package(source,work,prefix,budget):
    source=Path(source);work=Path(work);work.mkdir(exist_ok=True,parents=True)
    b=work/'budget';s=work/'brush'
    budget_seeds(source,b,budget);stage(b,s)
    shutil.copyfile(b/'manifest.json',s/'manifest.json');shutil.copyfile(b/'budget.json',s/'budget.json')
    for name in ['cameras.txt','points3D.ply']:shutil.copyfile(b/'train/sparse/0'/name,s/'train/sparse/0'/name)
    trainzip=Path(str(prefix)+'-GPU-Training.zip');heldzip=Path(str(prefix)+'-Holdout.zip')
    with zipfile.ZipFile(trainzip,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in s.rglob('*'):
            if p.is_file():z.write(p,p.relative_to(s))
        z.write(Path(__file__).with_name('run_brush_pilot.py'),'run_brush_pilot.py')
    with zipfile.ZipFile(heldzip,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        z.write(source/'manifest.json','manifest.json')
        for p in (source/'holdout').rglob('*'):
            if p.is_file() and p.name not in ['points3D.ply','points3D.bin']:z.write(p,p.relative_to(source))
    m=json.load(open(source/'manifest.json'));tr={v['name'] for v in m['views'] if v['role']=='train'};he={v['name'] for v in m['views'] if v['role']=='holdout'}
    with zipfile.ZipFile(trainzip) as z:
        images={Path(p).name for p in z.namelist() if p.startswith('train/images/')};masks={Path(p).stem for p in z.namelist() if p.startswith('train/masks/')};assert images==tr and not images&he and masks=={Path(n).stem for n in tr}
        points=struct.unpack('<Q',z.read('train/sparse/0/points3D.bin')[:8])[0];assert points<=budget
    with zipfile.ZipFile(heldzip) as z:assert {Path(p).name for p in z.namelist() if p.startswith('holdout/images/')}==he
    report=json.load(open(b/'budget.json'));report.update({'trainingImages':len(tr),'heldoutImages':len(he),'trainingArchiveSha256':sha(trainzip),'holdoutArchiveSha256':sha(heldzip)})
    Path(str(prefix)+'-validation.json').write_text(json.dumps(report,indent=2));print(report)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('work');p.add_argument('prefix');p.add_argument('--budget',type=int,default=380000);a=p.parse_args();package(a.source,a.work,a.prefix,a.budget)
