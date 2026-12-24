"""Encode exact synthetic city mesh depth/object ID and source-derived per
building median radiance. The gate verifies model visibility, not measured
real geometry. All sources public and licensed."""
import json,numpy as np
from PIL import Image
from pathlib import Path
p=Path('quality-pilot-387/physical-west-sources-405');m=json.load(open(p/'manifest.json'));v=json.load(open(p/'visibility-report.json'));N=v['totalObjects'];rows=[];stats={mode:{} for mode in ['day','dusk','night']}
for s in m['sources']:
 q=np.load(p/(s['key']+'-visibility.npz'));D=q['distance'];I=q['objectId'];H,W=D.shape
 d=np.uint16(np.rint(np.clip(D/3500,0,1)*65535));enc=np.stack([np.uint8(d>>8),np.uint8(d&255),I],-1);fn=p/(s['key']+'-depth-id.png');Image.fromarray(enc).save(fn,compress_level=5)
 a=np.asarray(Image.open(s['sourceFile']).convert('RGBA').resize((W,H),Image.Resampling.BILINEAR));support=(a[...,3]>192)&(I>0)&(D<3500)
 per={}
 for id in np.unique(I[support]):
  c=a[(I==id)&support,:3]
  if len(c)<5:continue
  med=np.median(c,axis=0);per[int(id)]={'pixels':len(c),'medianRGB':med.tolist()}
  stats[s['mode']].setdefault(int(id),[]).append((len(c),med))
 s['visibilityTexture']=str(fn);s['visibilityResolution']=[W,H];s['actualSourceAlphaAndModeledVisibilityPixels']=int(support.sum());s['coveredPhysicalObjects']=len(per)
 rows.append({'key':s['key'],'mode':s['mode'],'syntheticHits':int((I>0).sum()),'photoAndVisibilityPixels':int(support.sum()),'coveredPhysicalObjects':len(per)})
for mode,ss in stats.items():
 # Actual observed aggregate color only; absent buildings fall back on PBR
 # native geometry material. Alpha records whether source support is adequate.
 lut=np.zeros((1,256,4),'u1');objstats=[]
 for i,c in ss.items():
  med=np.median(np.stack([q[1] for q in c]),axis=0);count=sum(q[0] for q in c)
  if count<20:continue
  lut[0,i,:3]=np.uint8(np.clip(med,0,255));lut[0,i,3]=255
  objstats.append({'objectId':i,'pixels':count,'sources':len(c)})
 Image.fromarray(lut).save(p/(mode+'-building-tint.png'));print(mode,'tint objects',len(objstats),flush=True)
(p/'manifest.json').write_text(json.dumps(m,indent=2));(p/'encoded-visibility-report.json').write_text(json.dumps({'sources':rows,'buildingTintCounts':{k:len(v) for k,v in stats.items()},'limits':'Depth and object-ID from exact authored city mesh ray casting. Color mask from real licensed source photos. Gating tests physical model visibility, not completeness/accuracy of actual city geometry.'},indent=2));print(rows)
