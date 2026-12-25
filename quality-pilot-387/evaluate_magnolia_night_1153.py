"""Actual physical night comparisons at two distinct eye-height stations.
No matched date/exposure public photo at these virtual poses. Describe
measured framebuffer change inside projected mapped tower envelope and
unobstructed upper sky; no accuracy/photoreal claim. Source photos inform
the modeled lights/haze, not direct pixel-matched evaluation.
"""
import numpy as np,json,math,sys,os
from PIL import Image,ImageDraw
from pathlib import Path
p=Path('quality-pilot-387');d=p/'magnolia-night-1135-actual';G=json.load(open(p/'north-context-1016/actual-north-context-1029-private.json'))[85];assert G['object']=='solid north context 442978949';V=np.array(G['V']);cases=sys.argv[1:] or ['magnolia-eye-night','central-north-night'];suffix='-'+'-'.join(cases) if len(cases)==1 else '';variants=os.getenv('BUND_NIGHT_VARIANTS','base,magnolia,magnolia-haze').split(',');suffix+=('-partial' if len(variants)<3 else '');proof=Image.new('RGB',(len(variants)*640,len(cases)*450),'#222');D=ImageDraw.Draw(proof);rows=[]
for j,k in enumerate(cases):
 C=np.array(json.load(open(d/'base'/f'{k}-report.json'))['cameraWorldM']);T=np.array([710,130,-1289] if k.startswith('magnolia') else [110,9,-620]);fw=T-C;fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=np.stack([rr,dd,fw]);W,H=Image.open(d/'base'/f'{k}-oidn.png').size;f=W/(2*np.tan(np.deg2rad(70/2)));v=(V-C)@R.T;uv=v[:,:2]/v[:,2,None]*f+[W/2,H/2];mask=Image.new('L',(W,H));dr=ImageDraw.Draw(mask)
 for face in G['F']:
  if (v[face,2]>0).all():dr.polygon([tuple(x) for x in uv[face]],fill=255)
 m=np.asarray(mask)>0;Y,X=np.mgrid[:H,:W];sky=Y<H*.14;row={'case':k,'stationM':float(C[2]),'projectedTowerEnvelopePixels':int(m.sum()),'variants':{}}
 for i,b in enumerate(variants):
  im=Image.open(d/b/f'{k}-oidn.png').convert('RGB');a=np.asarray(im,dtype='f4')/255;gray=a@np.array([.2126,.7152,.0722]);gold=(a[...,0]>.55)&(a[...,1]>.40)&(a[...,0]>1.24*a[...,2])&(a[...,1]>1.13*a[...,2])&m
  row['variants'][b]={'towerEnvelopeMeanRGB':a[m].mean(0).tolist() if m.any() else None,'towerEnvelopeMeanLuminance':float(gray[m].mean()) if m.any() else None,'goldDominantPixelsInEnvelope':int(gold.sum()),'upperSkyMedianRGB':np.median(a[sky],0).tolist()}
  proof.paste(im.resize((640,426)),(640*i,450*j));D.text((i*640+5,j*450+429),f'{k} | {b}',fill='white')
 rows.append(row)
proof.save(d/f'magnolia-1153{suffix}-comparison-private.jpg',quality=95)
rep={'rows':rows,'limits':'Actual OIDN physical night renders at the listed source-independent walking positions. Projected full tower envelope may contain occluders, so descriptive framebuffer photometry only. Upper sky rectangle approximate unobstructed region; no matched nighttime reference at these poses. Review actual visual quality, not a claimed photometric accuracy gain.'};(d/f'magnolia-1153{suffix}-evaluation-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))
