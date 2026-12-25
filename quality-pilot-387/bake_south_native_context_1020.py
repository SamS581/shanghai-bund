"""Fixed planar native facade color for corrected southern shells.
Depth must agree with each independently swept source; two widely spaced
training views must corroborate texture color. Unobserved parts transparent.
No original holdout used and no geometry invented."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import distance_transform_edt
cv2.setNumThreads(1);p=Path(__file__).resolve().parent;src=p/'south-finance-981';st=p/'south-city-native-1014';out=p/'south-native-context-1020';out.mkdir(exist_ok=True)
G=json.load(open(src/'context-ray-1000-private.json'))['geometry'];cap=json.load(open(src/'hotel-cap-1011-public.json'));audit=json.load(open(st/'plane-audit-1017-public.json'))
refs=[]
for f in sorted(st.glob('*-depth-private.npz')):
 a=np.load(f);good=a['crossSupported'];D=a['depth'];dist,nn=distance_transform_edt(~good,return_indices=True)
 name=f.name.replace('-depth-private.npz','');I=np.array(Image.open(src/(name+'-private.png')).convert('RGB'))
 refs.append({'name':name,'C':a['C'],'R':a['R'],'F':float(a['F']),'I':I,'D':D[tuple(nn)],'distancePx':dist,'shape':good.shape})
def sample(P,N,a):
 v=P-a['C'];w=v@a['R'].T;dep=w[...,2];h,ww=a['shape'];F=a['F'];u=F*w[...,0]/np.maximum(dep,.01)+ww/2-.5;y=F*w[...,1]/np.maximum(dep,.01)+h/2-.5
 x0=np.clip(np.rint(u).astype(int),0,ww-1);y0=np.clip(np.rint(y).astype(int),0,h-1)
 facing=-(v@N)/np.linalg.norm(v,axis=-1)
 ok=(u>2)&(u<ww-3)&(y>2)&(y<h-3)&(dep>100)&(facing>.25)&(a['distancePx'][y0,x0]<6)&(abs(a['D'][y0,x0]-dep)<np.maximum(5,.012*dep))&(P[...,1]>18)
 col=cv2.remap(a['I'],u.astype('f4'),y.astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
 return col,ok
manifest=[];stats=[]
for row in audit['rows']:
 if row['within6m']<35 or len(row['perAnchor'])<2:continue
 g=next(g for g in G if g['name']==row['object']);V=np.array(g['V']);N=np.array(row['planeNormalM']);center=V.mean(0)
 if g['name']==cap['object']:V[np.isclose(V[:,1],cap['oldTopM']),1]=cap['capM']
 fi=row['faceIndex'];pts=V[g['F'][fi]];T=np.cross([0,1,0],N);T/=np.linalg.norm(T);u=pts@T;H=pts[:,1].max()-pts[:,1].min();L=u.max()-u.min()
 O=T*u.min()+N*np.mean(pts@N);O[1]=pts[:,1].min()
 w=min(384,max(48,round(L*4)));h=min(512,max(72,round(H*3.5)));U,Vv=np.meshgrid(np.linspace(0,L,w),np.linspace(H,0,h));P=O+U[...,None]*T+Vv[...,None]*[0,1,0]
 poly=np.c_[(pts-O)@T/L*(w-1),(1-(pts[:,1]-O[1])/H)*(h-1)];mask=np.zeros((h,w),'u1');cv2.fillPoly(mask,[np.rint(poly).astype('i4')],1);mask=mask>0
 C=[];M=[]
 for a in refs:
  c,m=sample(P,N,a);C.append(c.astype('f4'));M.append(m&mask)
 C=np.stack(C);M=np.stack(M);votes=np.zeros_like(M,'u1')
 for i,a in enumerate(refs):
  for j,b in enumerate(refs):
   if i!=j and abs(a['C'][2]-b['C'][2])>60:votes[i]+=M[j]&(abs(C[i]-C[j]).mean(-1)<28)
 good=M&(votes>0);# per-face single best native reference ensures no ghosted blend
 i=int(good.sum((1,2)).argmax());valid=good[i];n,labels,s,c=cv2.connectedComponentsWithStats(valid.astype('u1'),8);keep=np.zeros(n,bool);keep[1:]=s[1:,4]>=45;valid=keep[labels];coverage=valid.sum()/max(1,mask.sum())
 q={'object':g['name'],'faceIndex':fi,'coverage':float(coverage),'supportedTexels':int(valid.sum()),'reference':refs[i]['name']};stats.append(q);print(q,flush=True)
 if coverage<.10 or valid.sum()<250:continue
 alpha=np.minimum(cv2.distanceTransform(valid.astype('u1'),cv2.DIST_L2,3)/2.3,1.);file=out/f'face-{len(manifest):02d}-rgba.png';Image.fromarray(np.dstack([C[i].astype('u1'),(alpha*255).astype('u1')])).save(file)
 manifest.append({**q,'planeOriginM':O.tolist(),'axisWorld':T.tolist(),'normalWorld':N.tolist(),'sizeM':[L,H],'texture':str(file.relative_to(p.parent))})
(out/'manifest-1020-private.json').write_text(json.dumps({'faces':manifest},indent=2));(out/'report-1020-public.json').write_text(json.dumps({'candidateFaces':len(stats),'qualifiedFaces':len(manifest),'qualifiedObjects':len(set(q['object'] for q in manifest)),'supportedTexels':sum(q['supportedTexels'] for q in manifest),'results':stats,'limits':'Fixed mapped plane candidate, native training crops, nearest cross-supported depth within six source pixels and 1.2%/5m axial distance, two viewpoints separated by >60m and color mean difference <28. Resampled texels not independent pixels.'},indent=2))
if manifest:
 grid=Image.new('RGB',(500*3,600*((len(manifest)+2)//3)),(50,60,70));d=ImageDraw.Draw(grid)
 for i,q in enumerate(manifest):
  im=Image.open(p.parent/q['texture']);im.thumbnail((480,540));x=i%3*500;y=i//3*600;grid.paste(im,(x,y),im);d.text((x+5,y+545),str(q['object'])+' face '+str(q['faceIndex']),fill='white');d.text((x+5,y+565),f'{q["coverage"]:.1%} supported',fill='white')
 grid.save(out/'proof-1020-private.jpg',quality=93)
