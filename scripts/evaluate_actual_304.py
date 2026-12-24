from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
p=Path('actual-304');out=Path('actual-304-eval');out.mkdir(exist_ok=True)
def read(f):return np.asarray(Image.open(f).convert('RGB'),dtype=np.float32)/255
def sheet(title,rows,path):
 S=300;h=326;c=Image.new('RGB',(S*3,h*len(rows)+30),'#202020');d=ImageDraw.Draw(c);d.text((10,8),title,fill='white')
 for i,(label,ref,b,a) in enumerate(rows):
  for j,f in enumerate([ref,b,a]):
   if f is not None:
    im=Image.open(f).convert('RGB').resize((S,S));c.paste(im,(j*S,30+i*h))
  d.text((5,30+i*h+S+4),label,fill='white')
 c.save(path,quality=90)
rec=[];rows=[]
for b in sorted((p/'gpu-baseline').glob('*.png')):
 a=p/'gpu-cpu-candidate'/b.name
 assert a.exists();B,A=read(b),read(a);name=b.stem;label={'1515658460441551':'North A','2507512109657329':'North B','29712271535075107':'North C'}[name.split('-')[0]]
 if name.endswith('240'):
  source=Path('direct-near-00/holdout/images')/(name.replace('-240','_240_0')+'.png');R=np.asarray(Image.open(source).convert('RGBA').resize((512,512),Image.Resampling.LANCZOS))/255;mask=R[:,:,3]>.98;old=float(np.mean(abs(B[mask]-R[:,:,:3][mask])));new=float(np.mean(abs(A[mask]-R[:,:,:3][mask])));rec.append({'case':name,'eligible':int(mask.sum()),'beforeMAE':old,'afterMAE':new,'changedPixels':int(np.sum(np.any(abs(A-B)>1/255,2)))});rows.append((label+f'  {old:.3f} → {new:.3f}',source,b,a))
 else:rec.append({'case':name,'changedPixels':int(np.sum(np.any(abs(A-B)>1/255,2)))});rows.append((label+'  walking eye-height',None,b,a))
sheet('ACTUAL WITHHELD PHOTO                 PRIOR WEBGL                            CPU-REFINED WEBGL',rows,out/'cpu-near00-actual-comparison.jpg')
rec2=[];rows2=[]
for b in sorted((p/'baseline').glob('*.png')):
 a=p/'candidate'/b.name;assert a.exists();B,A=read(b),read(a);n=b.stem;delta=abs(A-B);r={'case':n,'maxAbsDiff':float(delta.max()),'changedPixels':int(np.sum(np.any(delta>1/255,axis=2)))}
 if n.endswith('-dusk') or n.endswith('-night'):
  r['byteIdentical']=bool(np.array_equal(np.asarray(Image.open(b)),np.asarray(Image.open(a))))
 elif not n.endswith('-walk-eye'):
  ref=Path('day-ground-qa-304')/(n+'-reference.png');mask=np.asarray(Image.open(Path('day-ground-qa-304')/(n+'-ground-mask.png')))>250;R=read(ref);r.update({'eligible':int(mask.sum()),'beforeMAE':float(np.mean(abs(B[mask]-R[mask]))),'afterMAE':float(np.mean(abs(A[mask]-R[mask])))})
  rows2.append((n[-8:]+f"  {r['beforeMAE']:.3f} → {r['afterMAE']:.3f}",ref,b,a))
 rec2.append(r)
sheet('ACTUAL DAY PHOTO                    EXISTING WEBGL                         DAY-ONLY PHOTO PATCH',rows2,out/'day-ground-actual-comparison.jpg')
def agg(r):x=[a for a in r if 'beforeMAE' in a];return {'beforeMAE':float(np.mean([v['beforeMAE'] for v in x])),'afterMAE':float(np.mean([v['afterMAE'] for v in x])),'improvedViews':sum(v['afterMAE']<v['beforeMAE'] for v in x),'testedViews':len(x)}
report={'cpu':{'views':rec,'aggregate':agg(rec),'baselineQA':json.load(open(p/'gpu-baseline/report.json')),'candidateQA':json.load(open(p/'gpu-cpu-candidate/report.json'))},'day':{'views':rec2,'aggregate':agg(rec2),'baselineQA':json.load(open(p/'baseline/report.json')),'candidateQA':json.load(open(p/'candidate/report.json'))}}
(out/'report.json').write_text(json.dumps(report,indent=2));print('CPU',agg(rec));print('DAY',agg(rec2));print('regressions',[v for v in rec2 if 'byteIdentical' in v])
