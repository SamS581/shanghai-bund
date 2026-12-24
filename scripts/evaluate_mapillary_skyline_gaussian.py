import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
p=argparse.ArgumentParser();p.add_argument('heldout',type=Path);p.add_argument('training',type=Path);p.add_argument('report',type=Path);p.add_argument('--figure',type=Path);p.add_argument('--new-block-z',type=float);a=p.parse_args()
m=json.load(open(a.heldout/'manifest.json'));t=json.load(open(a.training/'training-report.json'));size=int(m['views'][0]['size']);rows=[];tags=['prior','initial','optimized'] if t.get('warmStarted') else ['initial','optimized']
def score(im,al,ref,mask):
 err=(im.astype(np.float32)-ref.astype(np.float32))/255;v=err[mask]
 return {'pixels':int(mask.sum()),'MAE':float(np.abs(v).mean()),'PSNR':float(-10*np.log10(max(np.mean(v*v),1e-9))),'alphaCoverage35':float((al[mask]>89).mean())}
ordered=sorted(m['views'],key=lambda q:q['C'][2]);show=[ordered[i] for i in np.rint(np.linspace(0,len(ordered)-1,3)).astype(int)];ids={q['id']:i for i,q in enumerate(show)}
canvas=Image.new('RGB',((len(tags)+1)*size+50,3*(size+34)+65),'#111827');d=ImageDraw.Draw(canvas);f=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',24);s=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',17)
d.text((12,10),'Three independent whole-photo holdouts — actual long-baseline skyline Gaussian training',font=f,fill='white')
for q in m['views']:
 id=q['id'];ref=np.array(Image.open(a.heldout/(id+'-color.png')).convert('RGB'));fit=np.array(Image.open(a.heldout/(id+'-fit.png')))>0;static=np.array(Image.open(a.heldout/(id+'-static.png')))>0;row={'id':id,'C':q['C'],'variants':{}}
 if id in ids:
    y=42+ids[id]*(size+34);canvas.paste(Image.fromarray(ref),(10,y));d.text((10,y+size+3),f'Withheld photo at z={q["C"][2]:.1f} m',font=s,fill='white')
 for j,tag in enumerate(tags):
    im=np.array(Image.open(a.training/('held-'+id+'-'+tag+'.png')).convert('RGB'));alpha=np.array(Image.open(a.training/('held-'+id+'-'+tag+'-alpha.png')))
    row['variants'][tag]={'seedSupported':score(im,alpha,ref,fit),'allStatic':score(im,alpha,ref,static)}
    if id in ids:
        x=20+(j+1)*size+j*5;canvas.paste(Image.fromarray(im),(x,y));v=row['variants'][tag]['allStatic'];d.text((x,y+size+3),f'{tag} · all-static MAE {v["MAE"]:.3f} · coverage {v["alphaCoverage35"]:.0%}',font=s,fill='white')
 rows.append(row)
report={'source':m['source'],'device':t['device'],'trainingSteps':t['completedSteps'],'resolution':size,'views':rows,'limits':'Entire original panoramas withheld, evaluated only at camera poses. Far skyline only. Gray indicates missing support, not sky or river.'}
for mask in ['seedSupported','allStatic']:
 report[mask+'Mean']={tag:{k:float(np.mean([r['variants'][tag][mask][k] for r in rows])) for k in ['MAE','PSNR','alphaCoverage35']} for tag in tags}
if a.new_block_z is not None:
 report['newVsPreviousBlock']={name:{mask:{tag:{k:float(np.mean([r['variants'][tag][mask][k] for r in subset])) for k in ['MAE','PSNR','alphaCoverage35']} for tag in tags} for mask in ['seedSupported','allStatic']} for name,subset in [('new',[r for r in rows if r['C'][2]>a.new_block_z]),('previous',[r for r in rows if r['C'][2]<=a.new_block_z])] if subset}
a.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='views'},indent=2))
if a.figure:
 d.text((12,canvas.height-23),'andreymaznyak / Mapillary CC BY-SA 4.0. Gray = no reconstructed geometry.',font=s,fill='#b9c8d5');canvas.save(a.figure,quality=90)
