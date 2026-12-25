"""Native dusk roof texture on exact existing measured triangular Peace Hotel
roof planes. Require repeated dark roof color (reject sky) and front-facing
observation; texture retains actual source slate/copper appearance. No new
roof geometry, and inaccessible rear faces unchanged."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw
p=Path(__file__).resolve().parent;d=p/'peace-body-1022';Q={q['name']:q for q in json.load(open(d/'views-1022-private.json')) if q['role']=='train'}
g=next(q for q in json.load(open(p/'west-context-959-faces-private.json')) if q['object']=='landmark 177998986 part 3');P=np.array(g['verticesWorldM']);cent=P.mean(0)
A={k:np.array(Image.open(d/(k+'-private.png')).convert('RGB')) for k in Q}
rows=[];proof=Image.new('RGB',(800,620),(45,55,65));dr=ImageDraw.Draw(proof)
for j,fi in enumerate([0,3]):
 v=P[g['faces'][fi]];O=v[0];T=v[1]-O;L=np.linalg.norm(T);T/=L;cross=v[2]-O;V=cross-T*(cross@T);H=np.linalg.norm(V);V/=H;N=np.cross(T,V);N/=np.linalg.norm(N)
 if (v.mean(0)-cent)@N<0:N=-N
 w,h=360,520;U,S=np.meshgrid(np.linspace(0,L,w),np.linspace(H,0,h));X=O+U[...,None]*T+S[...,None]*V
 uv=np.stack([(v-O)@T/L*(w-1),(1-(v-O)@V/H)*(h-1)],-1)
 mask=np.zeros((h,w),'u1');cv2.fillPoly(mask,[np.rint(uv).astype('i4')],1);mask=mask>0
 colors=[];masks=[];keys=[]
 for k,q in Q.items():
  C=np.array(q['C']);view=X-C;dist=np.linalg.norm(view,axis=-1);facing=-(view@N)/np.maximum(dist,1e-6)
  if np.median(facing[mask])<.24:continue
  R=np.array(q['R']);Z=view@R.T;W0,H0=q['shape'][::-1];F=q['F'];u=(F*Z[...,0]/Z[...,2]+W0/2-.5).astype('f4');y=(F*Z[...,1]/Z[...,2]+H0/2-.5).astype('f4');I=A[k]
  c=cv2.remap(I,u,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT).astype('f4')/255.
  # Observed dark roof away from sky. Luma condition conservatively excludes
  # bright sky and pale cornice; surfaces with unknown color remain original.
  l=c@np.array([.2126,.7152,.0722]);okay=mask&(Z[...,2]>0)&(facing>.24)&(u>3)&(u<W0-4)&(y>3)&(y<H0-4)&(l<.29)&(c.max(-1)<.39)
  colors.append(c);masks.append(okay);keys.append(k)
 if len(keys)<2:continue
 C=np.stack(colors);M=np.stack(masks);votes=np.zeros_like(M,'u1')
 for i in range(len(keys)):
  for k in range(len(keys)):
   if i!=k:votes[i]+=M[k]&(np.abs(C[i]-C[k]).mean(-1)<.065)
 good=M&(votes>0);ix=int(good.sum((1,2)).argmax());valid=good.any(0);idx=np.argmax(good,axis=0);idx=np.where(good[ix],ix,idx)
 n,lab,st,_=cv2.connectedComponentsWithStats(valid.astype('u1'),8);keep=np.zeros(n,bool);keep[1:]=st[1:,4]>60;valid=keep[lab];alpha=cv2.distanceTransform(valid.astype('u1'),cv2.DIST_L2,3)/4;alpha=np.minimum(alpha,1)
 rgb=np.take_along_axis(C,idx[None,:,:,None],axis=0)[0];im=Image.fromarray(np.uint8(np.dstack([np.clip(rgb,0,1),alpha])*255));file=d/f'peace-roof-face-{fi}-1043-rgba.png';im.save(file);proof.paste(im,(j*400,0),im);dr.text((j*400+5,570),f'Face {fi}: {valid.sum()/mask.sum():.1%} supported',fill='white')
 rows.append({'faceIndex':fi,'planeOriginM':O.tolist(),'axisU':T.tolist(),'axisV':V.tolist(),'normalWorld':N.tolist(),'sizeM':[L,H],'texture':file.name,'supportedTexels':int(valid.sum()),'faceCoverage':float(valid.sum()/mask.sum()),'primarySource':keys[ix],'sourceCount':len(keys),'medianSupportedSRGB':np.median(rgb[valid],axis=0).tolist() if valid.any() else None})
proof.save(d/'peace-roof-1043-proof-private.jpg',quality=94);(d/'peace-roof-1043-public.json').write_text(json.dumps({'faces':rows,'limits':'Actual fixed roof triangles, two-source dark roof color agreement, no sky accepted; original rear and unknown regions unchanged. Dusk only candidate, no rendered test yet.'},indent=2));print(rows)
