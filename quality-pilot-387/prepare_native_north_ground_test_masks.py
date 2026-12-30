"""Freeze source-coordinate potential affected region before actual shader evaluation."""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import binary_dilation
P=Path.cwd();R=P/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
D=json.load((P/'north-ground-anti-duplicate-candidate-private.json').open());V=np.array(D['vertices']);F=D['faces'];B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
out=[]
for q in json.load((R/'original-corridor-middle-pudong-holdout-cameras-private.json').open()):
 i=q['row']
 if i not in (72,85):continue
 O=B@np.asarray(q['cameraLocalM']);A=np.array(q['cameraFrame']);z=(V-O)@B@A.T;pix=(np.array(q['principal'])+q['focalPx']*z[:,:2]/z[:,2:])*.8
 mask=Image.new('L',(880,560),0);draw=ImageDraw.Draw(mask)
 for f in F:
  a=pix[f]
  if (z[f,2]<=0).any() or min(a[:,0])>880 or max(a[:,0])<0 or min(a[:,1])>560 or max(a[:,1])<0:continue
  draw.polygon([tuple(p) for p in a],fill=255)
 # Include supported physical bank skirt, not arbitrary crop closure.
 for a,b in D['shoreEdges']:
  pts=np.array([V[a],V[b],[V[b,0],V[b,1],-7.5034],[V[a,0],V[a,1],-7.5034]])
  vv=(pts-O)@B@A.T
  if (vv[:,2]<=0).any():continue
  pp=(np.array(q['principal'])+q['focalPx']*vv[:,:2]/vv[:,2:])*.8
  draw.polygon([tuple(p) for p in pp],fill=255)
 core=np.array(mask)>0;region=binary_dilation(core,iterations=2)
 # The fixed geometry-defined affected region can include occluded pixels.
 # Holdout appearance is used only after rendering for independent evaluation.
 Image.fromarray(np.uint8(region*255)).save(P/f'north-ground-q{i}-affected-mask-private.png')
 ys,xs=np.where(region);record=dict(row=i,projectedSilhouettePixels=int(core.sum()),affectedPixels=int(region.sum()),bbox=[int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)])
 out.append(record);print(record)
(P/'north-ground-native-test-mask-report.json').write_text(json.dumps(out,indent=2))
