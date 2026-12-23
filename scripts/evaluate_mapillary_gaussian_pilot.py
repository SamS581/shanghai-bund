"""Score actual trained Gaussian renders against the three entire held-out
photos, on both the predefined seed-support and all-static masks."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
p=argparse.ArgumentParser();p.add_argument('heldout',type=Path);p.add_argument('training',type=Path);p.add_argument('report',type=Path);p.add_argument('--figure',type=Path);a=p.parse_args()
manifest=json.load(open(a.heldout/'manifest.json'));train=json.load(open(a.training/'training-report.json'));rows=[]
def score(img,alpha,ref,mask):
    err=np.abs(img.astype(np.float32)-ref)/255;d=err[mask]
    return {'pixels':int(mask.sum()),'MAE':float(d.mean()),'PSNR':float(-10*np.log10(max(np.mean(d*d),1e-9))),'alphaCoverage35':float((alpha[mask]>89).mean()),'alphaCoverage80':float((alpha[mask]>204).mean())}
size=int(round(manifest['views'][0]['size']*train['resize']))
if a.figure:
    out=Image.new('RGB',(3*size*2+45,3*(size+38)+80),'#111827');draw=ImageDraw.Draw(out);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',19);small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',15)
    # Downscale layout to 3 columns across, reference / initial / optimized.
    out=Image.new('RGB',(3*size+40,3*(size+34)+80),'#111827');draw=ImageDraw.Draw(out);draw.text((12,10),'Three complete withheld views — Gaussian pilot (west sector)',font=font,fill='white')
for i,q in enumerate(manifest['views']):
    id=q['id'];ref=np.array(Image.open(a.heldout/(id+'-color.png')).resize((size,size),Image.Resampling.LANCZOS)).astype(np.float32)
    mask=np.array(Image.open(a.heldout/(id+'-fit.png')).resize((size,size),Image.Resampling.NEAREST))>0
    static=np.array(Image.open(a.heldout/(id+'-static.png')).resize((size,size),Image.Resampling.NEAREST))>0
    row={'id':id,'fitPixels':int(mask.sum()),'staticPixels':int(static.sum()),'variants':{}}
    if a.figure:
        y=42+i*(size+34);out.paste(Image.fromarray(np.uint8(ref)),(10,y));draw.text((10,y+size+3),'Held-out photo',font=small,fill='white')
    for j,tag in enumerate(['initial','optimized']):
        im=np.array(Image.open(a.training/('held-'+id+'-'+tag+'.png')).convert('RGB')).astype(np.float32)
        alpha=np.array(Image.open(a.training/('held-'+id+'-'+tag+'-alpha.png')))
        row['variants'][tag]={'seedSupported':score(im,alpha,ref,mask),'allStatic':score(im,alpha,ref,static)}
        if a.figure:
            x=20+(j+1)*size+j*5;out.paste(Image.fromarray(np.uint8(im)),(x,y));v=row['variants'][tag]['seedSupported'];draw.text((x,y+size+3),f'{tag} · PSNR {v["PSNR"]:.1f} dB · coverage {v["alphaCoverage35"]:.0%}',font=small,fill='white')
    rows.append(row)
report={'source':'andreymaznyak / Mapillary CC BY-SA 4.0. Complete heldout panorama views not accessed during optimization.','trainingSteps':train['completedSteps'],'renderResolution':size,'device':train['device'],'limits':'Western-sector static photo masks and predefined seed coverage; common provider poses; gray background shows unrepresented regions. Coverage is separately reported; model is not complete lifelike reconstruction.','views':rows}
for key in ['seedSupported','allStatic']:
    report[key+'Mean']={tag:{m:float(np.mean([r['variants'][tag][key][m] for r in rows])) for m in ['MAE','PSNR','alphaCoverage35','alphaCoverage80']} for tag in ['initial','optimized']}
a.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='views'},indent=2))
if a.figure:
    draw.text((12,out.height-29),'Source: andreymaznyak / Mapillary, CC BY-SA 4.0. Gray = unmodeled. Actual optimized Gaussian renders.',font=small,fill='#b9c8d5');out.save(a.figure,quality=92)
