"""Evaluate a shared model at whole withheld panorama positions × four headings."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
def score(im,alpha,ref,m):
 d=(im.astype(np.float32)-ref.astype(np.float32))/255;v=d[m]
 if not len(v):return {'pixels':0,'MAE':None,'PSNR':None,'alphaCoverage35':None}
 return {'pixels':int(m.sum()),'MAE':float(np.abs(v).mean()),'PSNR':float(-10*np.log10(max(np.mean(v*v),1e-9))),'alphaCoverage35':float((alpha[m]>89).mean())}
p=argparse.ArgumentParser();p.add_argument('heldout',type=Path);p.add_argument('training',type=Path);p.add_argument('report',type=Path);p.add_argument('--figure',type=Path);p.add_argument('--new-block-z',type=float);p.add_argument('--figure-photo-id');a=p.parse_args()
m=json.load(open(a.heldout/'manifest.json'));t=json.load(open(a.training/'training-report.json'));rows=[];tags=['prior','initial','optimized'];sectors=['west','north','east','south']
size=int(round(m['views'][0]['size']*t['resize']));ordered=sorted({q['photoId']:q['C'][2] for q in m['views']}.items(),key=lambda v:v[1]);middle=a.figure_photo_id or ordered[len(ordered)//3][0];assert middle in {v[0] for v in ordered}
canvas=Image.new('RGB',(4*size+50,4*(size+32)+80),'#111827');draw=ImageDraw.Draw(canvas);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',18);small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',13)
draw.text((12,10),'One whole withheld panorama — four directions / one shared 3D model',font=font,fill='white')
for q in m['views']:
 id=q['id'];ref=np.array(Image.open(a.heldout/(id+'-color.png')).resize((size,size),Image.Resampling.LANCZOS));fit=np.array(Image.open(a.heldout/(id+'-fit.png')).resize((size,size),Image.Resampling.NEAREST))>0;static=np.array(Image.open(a.heldout/(id+'-static.png')).resize((size,size),Image.Resampling.NEAREST))>0
 row={'id':id,'photoId':q['photoId'],'sector':q['sector'],'cameraZ':q['C'][2],'variants':{}}
 if q['photoId']==middle:
    y=42+sectors.index(q['sector'])*(size+32);canvas.paste(Image.fromarray(ref),(10,y));draw.text((10,y+size+3),q['sector'].upper()+' / reference',font=small,fill='white')
 for j,tag in enumerate(tags):
    im=np.array(Image.open(a.training/('held-'+id+'-'+tag+'.png')).convert('RGB'));alpha=np.array(Image.open(a.training/('held-'+id+'-'+tag+'-alpha.png')))
    assert im.shape==ref.shape and alpha.shape==fit.shape
    row['variants'][tag]={'seedSupported':score(im,alpha,ref,fit),'allStatic':score(im,alpha,ref,static)}
    if q['photoId']==middle:
        x=20+(j+1)*size+j*7;canvas.paste(Image.fromarray(im),(x,y));v=row['variants'][tag]['seedSupported'];draw.text((x,y+size+3),f'{tag} MAE {v["MAE"]:.3f} / coverage {v["alphaCoverage35"]:.0%}',font=small,fill='white')
 rows.append(row)
def means(items):
 return {tag:{mask:{k:float(np.mean([r['variants'][tag][mask][k] for r in items if r['variants'][tag][mask][k] is not None])) for k in ['MAE','PSNR','alphaCoverage35']} for mask in ['seedSupported','allStatic']} for tag in tags}
report={'source':m['source'],'device':t['device'],'trainingSteps':t['completedSteps'],'renderResolution':size,'wholeHeldoutPhotos':sorted({r['photoId'] for r in rows}),'meanAllDirections':means(rows),'bySector':{s:means([r for r in rows if r['sector']==s]) for s in sectors},'byBlock':{name:means(items) for name,items in [('south',[r for r in rows if r['cameraZ']>=-61]),('north',[r for r in rows if r['cameraZ']<-61])] if items},'views':rows,'limits':'Gray is absent reconstruction. Heldout source pixels absent from optimization. Prior is the previous optimized model (western sector or 35 m shared field); initial is seed-augmented unoptimized global model; optimized is shared trained global model. Static masks imperfect; no dynamic people, pavement, sky or water reconstruction.'}
if a.new_block_z is not None:report['newVsPreviousBlock']={name:means(items) for name,items in [('new',[r for r in rows if r['cameraZ']>a.new_block_z]),('previous',[r for r in rows if r['cameraZ']<=a.new_block_z]) ] if items}
a.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='views'},indent=2))
if a.figure:
 draw.text((12,canvas.height-26),'andreymaznyak / Mapillary CC BY-SA 4.0. Gray = unobserved reconstruction; actual trained renders.',font=small,fill='#b9c8d5');canvas.save(a.figure,quality=92)
