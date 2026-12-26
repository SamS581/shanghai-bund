"""Geometry-only textured projection of the qualified inferred walk candidate.
Original licensed scan texture, fixed two orthographic headings, six sample
poses. Painter preview, NOT Cycles/physical rendering, motion capture or proof
of real locomotion. Inspect gross deformation before using costly actual test.
"""
import json,numpy as np,cv2,math
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/assets/hsrd-1438');r=p/'rig-pilot-1472/idle-skin-1474';d=r/'walk-ik-1481';o=d/'geometry-preview-1483';o.mkdir(exist_ok=True)
Q=json.load(open(d/'walk-ik-1481-public.json'));assert Q['qualifiedPrimitiveGaitGeometry'];R=json.load(open(r/'idle-skin-1474-public.json'));A=np.load(r/'idle-clothed-scan-1474-private.npz');B=np.load(d/'walk-ik-1481-private.npz');V=A['sourcePositionsLOD1'];F=A['F'];UV=A['UV'];L=A['UVIndices'];frames=B['phasePositions'];fwd=B['forward']
I=np.asarray(Image.open(p/'mesh-1441'/R['sourceTexturePath']).convert('RGB'));h,w=I.shape[:2];cent=UV[L].mean(1);color=I[np.clip(((1-cent[:,1])*(h-1)).astype('i4'),0,h-1),np.clip((cent[:,0]*(w-1)).astype('i4'),0,w-1)].astype('f4')
cv2.setNumThreads(1);W,H=320,420;scale=(H-55)/np.ptp(V[:,2]);centerY=H-30.;rows=[];ims=[]
for j,direction in enumerate((fwd,np.array([-fwd[1],fwd[0],0.]))):
 direction=direction/np.linalg.norm(direction);right=np.array([-direction[1],direction[0],0.]);light=np.array([direction[0]*.65,direction[1]*.65,.76])
 for k in (0,2,4,6,8,10):
  X=frames[k];P=X[F];N=np.cross(P[:,1]-P[:,0],P[:,2]-P[:,0]);N/=np.maximum(np.linalg.norm(N,axis=1)[:,None],1e-8);px=W/2+scale*(X@right);py=centerY-scale*X[:,2];depth=P.mean(1)@direction;coords=np.rint(np.stack([px,py],axis=1)).astype('i4');bg=np.full((H,W,3),(218,217,214),'u1');shade=.64+.36*np.clip(abs(N@light),0,1);col=np.uint8(np.clip(color*shade[:,None],0,255));tri=coords[F];order=np.argsort(depth)
  for i in order:cv2.fillConvexPoly(bg,tri[i],tuple(int(x)for x in col[i]),lineType=cv2.LINE_8)
  im=Image.fromarray(bg);im.save(o/f'geometry-heading-{j}-phase-{k}.jpg',quality=93);ims.append(im);rows.append({'heading':j,'phaseIndex':k,'timeS':float(B['times'][k]),'sourceFaceCount':len(F),'isActualPhysicalRender':False});print('1483 projection',j,k,flush=True)
proof=Image.new('RGB',(6*W,2*(H+22)),'#222');g=ImageDraw.Draw(proof)
for i,(im,row) in enumerate(zip(ims,rows)):
 x=(i%6)*W;y=(i//6)*(H+22);proof.paste(im,(x,y));g.text((x+4,y+H+3),f"Geometry-only {row['timeS']:.2f}s",fill='white')
proof.save(o/'geometry-only-walk-1483-private.jpg',quality=94);(o/'geometry-only-1483-public.json').write_text(json.dumps({'rows':rows,'limits':'Approximate orthographic textured scan-face projection of inferred in-place morph, fixed headings and sample phases. Not physical lighting or motion capture. Visual check only.'},indent=2))
