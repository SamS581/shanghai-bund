"""Estimate a physically coherent window-occupancy prior from observed dusk
facade rectifications. The light state is inferred, never claimed measured
nighttime. Map integer bays to full openings and keep sky/unsupported cells out.
No reserved image is used."""
from pathlib import Path
import numpy as np,json,math
from PIL import Image
p=Path(__file__).resolve().parent/'north-context-1016/joint-bank-1091'
src=p/'facade-atlas-1105';out=p/'whole-window-1161';out.mkdir(exist_ok=True)
r=json.load(open(src/'report-1105-private.json'));targets={76,82,92,90,78,110};qualified=[]
for q in r['faces']:
 if q['objectId'] not in targets: continue
 im=np.array(Image.open(src/q['texture']).convert('RGBA')); H,W=im.shape[:2]
 w,h=q['sizeM'];xp=q['horizontalPitchM'] or 3.4;yp=q['verticalPitchM'] or 3.9
 nx=max(1,round(w/xp));ny=max(1,round(h/yp));x=(np.arange(W)+.5)/W;y=1-(np.arange(H)+.5)/H
 idxX=np.minimum(nx-1,(x*nx).astype(int));idxY=np.minimum(ny-1,(y*ny).astype(int))
 # Qualify full cell using source alpha=observed (inferred is generally lower alpha).
 rgba=im/255.; valid=rgba[:,:,3]>.75; l=rgba[:,:,:3]@np.array([.2126,.7152,.0722])
 cell=[]
 for j in range(ny):
  for i in range(nx):
   mask=(idxY[:,None]==j)&(idxX[None,:]==i);v=mask&valid
   if v.sum()<4 or v.sum()<.36*mask.sum():continue
   c=rgba[:,:,:3][v];lv=l[v]
   # High luminance *and* warm or neutral light. Reject cyan sky-like source pixels.
   warm=(c[:,0]>=c[:,2]-.025);bright=(lv>=.72)&warm
   score=float((lv[bright]-.55).sum()/max(1,len(lv)))
   cell.append((i,j,score,float(np.median(lv)),np.median(c[bright],0).tolist() if bright.any() else None,float(bright.mean())))
 if len(cell)<4:continue
 # A sparse representative window state. Higher-scoring, strongly supported cells first.
 candidates=sorted((a for a in cell if a[2]>.035 and a[5]>.13 and a[4] is not None),key=lambda a:a[2],reverse=True)
 selected=candidates[:max(1,round(len(cell)*.13))]
 if not selected:continue
 # Inset within each discrete opening, not photographic bright fragments.
 pix=24; tex=np.zeros((ny*pix,nx*pix,4),np.uint8)
 for i,j,score,lv,c,bf in selected:
  xx=i*pix; yy=(ny-1-j)*pix; cc=(np.clip(np.array(c),[.30,.20,.08],[1,1,1])*255+.5).astype(np.uint8)
  tex[yy+5:yy+19,xx+4:xx+20,:3]=cc;tex[yy+5:yy+19,xx+4:xx+20,3]=255
 f=f"{q['objectId']:03}-{q['face']}-whole-window-private.png";Image.fromarray(tex).save(out/f)
 qualified.append({k:q[k] for k in ('object','objectId','face','vertexIndices','cornersWorld','sizeM')}|{'texture':f,'bays':nx,'floors':ny,'inferredBayPitchM':w/nx,'inferredFloorPitchM':h/ny,'pitchSource':[q['horizontalPitchM'],q['verticalPitchM']],'supportedCells':len(cell),'inferredLitCells':len(selected),'candidateCells':len(candidates),'sourceMedianLightRGB':np.median([a[4] for a in selected],0).tolist()})
report={'faces':qualified,'limits':'Whole-cell light-state prior from high-alpha dusk training atlas; inferred pitch where insufficient source periodicity, unsupported cells dark. No actual nighttime occupancy asserted.'}
(out/'report-1161-private.json').write_text(json.dumps(report,indent=2))
public={'qualifiedFaces':len(qualified),'objects':len(set(a['objectId'] for a in qualified)),'supportedCells':sum(a['supportedCells'] for a in qualified),'inferredLitCells':sum(a['inferredLitCells'] for a in qualified),'perObject':[{'objectId':i,'faces':sum(a['objectId']==i for a in qualified),'supportedCells':sum(a['supportedCells'] for a in qualified if a['objectId']==i),'litCells':sum(a['inferredLitCells'] for a in qualified if a['objectId']==i)} for i in sorted(set(a['objectId'] for a in qualified))],'limits':report['limits']}
(out/'report-1161-public.json').write_text(json.dumps(public,indent=2));print(json.dumps(public,indent=2))
