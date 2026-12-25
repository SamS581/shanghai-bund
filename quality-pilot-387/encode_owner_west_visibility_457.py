"""16-bit grouped source object IDs, depth RGB separate to avoid alpha premultiply.
Includes entire expanded mapped physical context. Building tint median observed
source color; no geometry survey claim."""
import sys,json,numpy as np
from PIL import Image
from pathlib import Path
tag=sys.argv[1];p=Path('quality-pilot-387/private-west-day-sources-457');m=json.load(open(p/'manifest.json'));v=json.load(open(p/'visibility-report.json'));rows=[];stats={k:{} for k in ['day','dusk','night']}
for s in m['sources']:
 q=np.load(p/(s['key']+'-visibility.npz'));D=q['distance'];I=q['objectId'];H,W=D.shape
 d=np.uint16(np.rint(np.clip(D/3500,0,1)*65535));zero=np.zeros_like(d,'u1');enc=np.stack([np.uint8(d>>8),np.uint8(d&255),zero],-1);idenc=np.stack([np.uint8(I>>8),np.uint8(I&255),zero],-1)
 fn=p/(s['key']+'-depth.png');fi=p/(s['key']+'-id.png');Image.fromarray(enc).save(fn,compress_level=5);Image.fromarray(idenc).save(fi,compress_level=5)
 a=np.asarray(Image.open(s['sourceFile']).convert('RGBA').resize((W,H),Image.Resampling.BILINEAR));support=(a[...,3]>192)&(I>0)&(D<3500);per={}
 for i in np.unique(I[support]):
  c=a[(I==i)&support,:3]
  if len(c)<5:continue
  med=np.median(c,axis=0);per[int(i)]={'pixels':len(c),'medianRGB':med.tolist()};stats[s['mode']].setdefault(int(i),[]).append((len(c),med))
 s['visibilityTexture']=str(fn);s['idTexture']=str(fi);s['visibilityResolution']=[W,H];s['actualSourceAlphaAndModeledVisibilityPixels']=int(support.sum());s['coveredPhysicalObjects']=len(per)
 rows.append({'key':s['key'],'mode':s['mode'],'syntheticHits':int((I>0).sum()),'photoAndVisibilityPixels':int(support.sum()),'coveredPhysicalObjects':len(per)})
# ID index lookup (512 or 1024 entries), observed median per modeled building.
size=2**int(np.ceil(np.log2(max(v['objectNames'].values())+1)))
for mode,ss in stats.items():
 lut=np.zeros((1,size,4),'u1')
 for i,c in ss.items():
  med=np.median(np.stack([q[1] for q in c]),axis=0);count=sum(q[0] for q in c)
  if count<20:continue
  lut[0,i,:3]=np.uint8(np.clip(med,0,255));lut[0,i,3]=255
 Image.fromarray(lut).save(p/(mode+'-building-tint.png'));print(tag,mode,'tint',int((lut[...,3]>0).sum()),flush=True)
(p/'manifest.json').write_text(json.dumps(m,indent=2));(p/'encoded-visibility-report.json').write_text(json.dumps({'bank':tag,'sources':rows,'tintTextureWidth':size,'limits':'Physical geometry ray depth and 16-bit identity; real source alpha and color. Not a real city survey.'},indent=2));print(rows)
