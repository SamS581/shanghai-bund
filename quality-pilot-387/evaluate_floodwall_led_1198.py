"""Actual independent modern offshore camera and translated edge eye.
Fixed wall/water regions selected from independent source, no source
pixels used in procedural pattern."""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'modern-west-night-1187/actual';w=p/'floodwall-night-1196/actual-walk';k='west-00'
I=[Image.open(q).convert('RGB') for q in (d/(k+'-ref-undistorted.png'),d/'projected'/(k+'-oidn.png'),d/'led'/(k+'-oidn.png'))];a=[np.asarray(q,'f4')/255 for q in I];W,H=I[0].size
rows={}
for key,(y0,y1) in {'wallFX':(.765,.855),'riverReflection':(.865,.98)}.items():
 M=np.zeros((H,W),bool);M[round(y0*H):round(y1*H),round(.03*W):round(.97*W)]=True;be=float(np.abs(a[1][M]-a[0][M]).mean());ce=float(np.abs(a[2][M]-a[0][M]).mean());rows[key]={'pixels':int(M.sum()),'priorMAE':be,'candidateMAE':ce,'relativeImprovementPct':100*(1-ce/max(be,1e-8)),'candidateMinusPriorMAE':float(np.abs(a[2][M]-a[1][M]).mean())}
panel=Image.new('RGB',(W*3,H+24+512+24),'#222');dr=ImageDraw.Draw(panel)
for j,(im,label) in enumerate(zip(I,('Independent April 2026','Prior physical renderer','LED effect actual renderer'))):panel.paste(im,(j*W,0));dr.text((j*W+4,H+4),label,fill='white')
walk=[]
for j,v in enumerate(('base','led')):
 im=Image.open(w/(v+'-oidn.png')).convert('RGB');walk.append(np.asarray(im,'f4')/255);panel.paste(im,(j*W,H+24));dr.text((j*W+4,H+24+512+4),'Actual walking edge '+v,fill='white')
panel.save(d/'comparison-led-1198-private.jpg',quality=94)
rep={'regions':rows,'translatedActualWalkMeanAbsChange':float(np.abs(walk[1]-walk[0]).mean()),'limits':'World-fixed estimated LED effect on authored retaining wall; independent 2026 source appearance and unmatched translated walking eye. Lighting state, river motion, and wall alignment may differ. No actual flowing water claim.'}
(d/'evaluation-led-1198-public.json').write_text(json.dumps(rep,indent=2));print(rep)
