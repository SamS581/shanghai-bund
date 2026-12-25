"""Native masked Customs main facade atlas on the measured seven-window plane.
Use per-window training residuals to correct small source alignment offsets.
No foliage, moving foreground, sky or held-out source projected."""
import numpy as np,json,cv2
from pathlib import Path
from PIL import Image
p=Path('quality-pilot-387/customs-front-661');r=json.load(open(p/'window-axes-662-private.json'));base=json.load(open(p.parent/'customs-south-clock-592/lower-shaft-fit-612-private.json'));C0=np.array(base['centerXZ']);a=np.deg2rad(r['orientationEastDeg']);E=np.array([np.cos(a),np.sin(a)]);N=np.array([np.sin(a),-np.cos(a)]);C=C0+r['eastOffsetFromTowerM']*E
W,H=960,440;n0,n1=-18.65,18.65;y0,y1=r['bottomY']-.30,r['topY']+.45
x=np.linspace(n0,n1,W,endpoint=False)+(n1-n0)/W*.5;y=np.linspace(y1,y0,H,endpoint=False)-(y1-y0)/H*.5;xx,yy=np.meshgrid(x,y);XZ=C+N*xx[...,None];X=np.stack([XZ[...,0],yy,XZ[...,1]],-1)
M={int(q['key'].split('-')[1]):q for q in json.load(open(p/'manifest.json'))['sources']}
obs={int(k):v for k,v in r['observations'].items()};X0=np.array(r['windowStripWorldM']);ntracks=(X0[:,0,[0,2]]-C)@N
polys={
20:[[(602,661),(829,618),(832,763),(607,786)]],
45:[[(723,632),(890,605),(890,775),(837,782),(833,705),(798,687),(770,667),(735,668)]],
120:[[(506,600),(963,617),(963,676),(920,677),(888,655),(855,676),(800,680),(763,706),(730,704),(700,676),(662,665),(630,654),(596,635),(550,630)]],
170:[[(611,627),(867,654),(867,669),(811,668),(788,691),(773,702),(756,736),(743,769),(617,775)]],
195:[[(644,639),(828,667),(828,768),(643,769)]],
220:[[(666,650),(810,669),(812,767),(668,757)]]}
def proj(P,k):
 s=M[k];q=(P-np.array(s['cameraWorldM']))@np.array(s['rotationWorldToCamera']).T;K=s['intrinsicsNormalized'];return (q[...,:2]/q[...,2:]*K[:2]+K[2:])*np.array(s['imageSize'])
colors=[];valid=[];scores=[];report=[]
for k,ps in polys.items():
 im=np.asarray(Image.open(p/f'view-{k}.jpg').convert('RGB'),dtype='f4')/255;mask=np.zeros(im.shape[:2],'u1');cv2.fillPoly(mask,[np.array(q,'i4') for q in ps],255);P=proj(X,k);t=proj(X0,k);corr=np.full((7,2,2),np.nan)
 for i,q in enumerate(obs[k]):
  for j,v in enumerate(q):
   if v is not None:corr[i,j]=np.asarray(v)-t[i,j]
 rows=[]
 for j in [0,1]:
  ok=np.isfinite(corr[:,j,0])
  if not ok.any():ok=np.isfinite(corr[:,0,0]);v=corr[:,0]
  else:v=corr[:,j]
  rows.append(np.stack([np.interp(xx,ntracks[ok],v[ok,h]) for h in [0,1]],-1))
 t=np.clip((yy-r['bottomY'])/(r['topY']-r['bottomY']),0,1)[...,None];P+=np.clip(t*rows[0]+(1-t)*rows[1],-10,10)
 u,v=P[...,0].astype('f4'),P[...,1].astype('f4');col=cv2.remap(im,u,v,cv2.INTER_CUBIC);mk=(cv2.remap(mask,u,v,cv2.INTER_NEAREST)>0)
 dist=np.linalg.norm(X-np.array(M[k]['cameraWorldM']),axis=-1);cos=((np.array(M[k]['cameraWorldM'])[[0,2]]-XZ)@E)/dist;score=np.maximum(cos,0)**2/dist**.65
 colors.append(col);valid.append(mk);scores.append(score);report.append({'camera':k,'visibleTexels':int(mk.sum())})
A=np.stack(colors);V=np.stack(valid);S=np.stack(scores)
# Choose a single clean sharp whole-wall source (camera 20); corroborate
# low-frequency color with other unoccluded photos, without per-texel
# switching which introduces ghost contours. 195/220 are alternative clear
# surfaces only at genuine unsupported edges. Tree-contaminated 120/170
# cannot supply any output color.
primary=0;secondary=list(polys).index(195);third=list(polys).index(220)
low=np.stack([cv2.GaussianBlur(c,(0,0),2.) for c in A])
match=(np.mean(abs(low-low[primary:primary+1]),axis=-1)<.20)&V
support=V[primary]&(match[secondary]|match[third]);regional=cv2.morphologyEx(support.astype("u1"),cv2.MORPH_CLOSE,np.ones((17,17),"u1"))>0
# Regionally confirmed wall coverage, preserving actual one-view sharp texture.
# Locally ambiguous texture remains single-source actual radiance, not claimed as cross-supported.
primaryValid=V[primary];alt=(~V[primary])&V[secondary]&V[third]&(np.mean(abs(low[secondary]-low[third]),axis=-1)<.18)
rgb=np.where(primaryValid[...,None],A[primary],A[secondary]);eligible=primaryValid|alt
alpha=np.clip(cv2.distanceTransform(eligible.astype('u1'),cv2.DIST_L2,3)/4,0,1)
Image.fromarray((np.clip(np.concatenate([rgb,alpha[...,None]],-1),0,1)*255).astype('u1'),'RGBA').save(p/'main-facade-663-rgba.png')
out={'planeCenterXZ':C.tolist(),'eastNormalAngleDeg':r['orientationEastDeg'],'alongRangeM':[n0,n1],'heightRangeM':[y0,y1],'resolution':[W,H],'corroboratedTexels':int((support|alt).sum()),'actualTextureTexels':int(eligible.sum()),'areaM2':float((support|alt).mean()*(n1-n0)*(y1-y0)),'coverage':float(eligible.mean()),'calibration':report,'limits':'Actual single-primary-view dusk radiance with regionally corroborated measured tall-window plane; independent color support separately counted. Stone relief, glass extent and unseen edge geometry remain approximate. No heldout source used.'}
(p/'main-facade-663-report-private.json').write_text(json.dumps(out,indent=2));print(out)
