"""Separate visually sharp archival candidates with explicit symmetry inpainting
and source-informed roof pediment texture. Never alter original evidence masks."""
from pathlib import Path
import json,cv2,numpy as np
O=Path(__file__).resolve().parent;cv2.setNumThreads(1)
d=json.load(open(O/'archival-fronts-public.json'))
profileAsia=[[0,0],[.00,.28],[.06,.29],[.07,.47],[.15,.62],[.18,.81],[.21,1],[.82,1],[.85,.82],[.89,.64],[.96,.47],[.97,.30],[1,.28],[1,0]]
profileClub=[[0,0],[0,.26],[.10,.31],[.49,1.0],[.51,1.0],[.90,.31],[1,.26],[1,0]]
for r in d['sources']:
 bid=r['way'];day=cv2.imread(str(O/r['dayAtlas']),cv2.IMREAD_UNCHANGED);alpha=day[...,3];h,w=alpha.shape
 # Fill only masked foreground occluders from the opposite architectural half.
 # Source images are near-frontal and façades architecturally symmetric; exact trim/lighting equality unverified.
 valid=alpha>0;mirror=day[:,::-1].copy();fy=np.arange(h)[:,None]/h
 fill=~valid&(mirror[...,3]>0)&(fy<.95)
 out=day.copy();out[fill]=mirror[fill];provenance=np.zeros(alpha.shape,'u1');provenance[valid]=255;provenance[fill]=128
 n=f'{bid}-archival-visual-day-symmetry-candidate-private.png';cv2.imwrite(str(O/n),out)
 gain=np.array(r['duskGainRGB'][::-1])
 dusk=out.copy();dusk[...,:3]=np.clip(out[...,:3].astype('f4')*gain,0,255).astype('u1');dusk[out[...,3]==0,:3]=0
 n2=f'{bid}-archival-visual-dusk-symmetry-candidate-private.png';cv2.imwrite(str(O/n2),dusk)
 pn=f'{bid}-archival-visual-provenance-private.png';cv2.imwrite(str(O/pn),provenance)
 im=cv2.imread(str(O/r['file']));ih,iw=im.shape[:2];px,py=r['preview'];ped=[]
 # Crop only source pediment walls, no sky flags or nearby buildings in geometry polygon.
 boxes=[(214,154,410,225),(637,154,835,225)]if bid=='178410323'else[(183,247,328,280),(725,247,868,280)]
 prof=profileAsia if bid=='178410323'else profileClub
 wallx0=r['cornersPreview'][0][0];wallx1=r['cornersPreview'][1][0]
 for idx,box in enumerate(boxes):
  x0,y0,x1,y1=box;X0,Y0,X1,Y1=map(round,[x0*iw/px,y0*ih/py,x1*iw/px,y1*ih/py]);piece=im[Y0:Y1+1,X0:X1+1];hh,ww=piece.shape[:2]
  pxy=np.round(np.array([[u*(ww-1),(1-v)*(hh-1)]for u,v in prof])).astype('i4')
  a=np.zeros((hh,ww),'u1');cv2.fillPoly(a,[pxy],255);rgba=np.dstack([piece,a]);rgba[a==0,:3]=0
  n3=f'{bid}-pediment-{idx}-day-private.png';cv2.imwrite(str(O/n3),rgba);rg=rgba.copy();rg[...,:3]=np.clip(rgba[...,:3].astype('f4')*gain,0,255).astype('u1')
  n4=f'{bid}-pediment-{idx}-dusk-tone-private.png';cv2.imwrite(str(O/n4),rg)
  # clamp left/right to exact body envelope; derive location from source relative x
  ped.append({'dayAtlas':n3,'duskToneAtlas':n4,'profileUV':prof,'uFrontNormalized':[float(np.clip((x0-wallx0)/(wallx1-wallx0),0,1)),float(np.clip((x1-wallx0)/(wallx1-wallx0),0,1))],'sourceBoxPreview':box})
 r['visualDayAtlas']=n;r['visualDuskToneAtlas']=n2;r['visualProvenance']=pn
 r['symmetryInferredPixels']=int(fill.sum());r['stillUnobservedPixels']=int((out[...,3]==0).sum())
 r['pedimentCandidates']=ped
 r['visualSelectionAdvice']='Sharp archival texture candidate is preferred for high-frequency detail in daylight or tone-matched dusk. Do not claim measured new geometry or independent photometric calibration; 2026 measured texture retained separately and composite not selected due visible blur.'
(O/'archival-visual-candidate-public.json').write_text(json.dumps(d,indent=2))
