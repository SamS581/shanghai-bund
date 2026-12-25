"""Fixed native facade appearance for corrected north-bank solids. Use the
1101 cross-supported training source pixels, fixed best camera per face and
alternate source for genuine coverage. Infer bounded material-only holes from
observed repeating facade pattern or low-frequency material color; distinguish
observed and inferred alpha, no invented structural geometry, no heldouts."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import distance_transform_edt,gaussian_filter
p=Path(__file__).resolve().parent;s=p/'north-context-1016';d=s/'joint-bank-1091';src=d/'native-projector-1101';out=d/'facade-atlas-1105';out.mkdir(exist_ok=True)
G=json.load(open(s/'actual-north-context-1029-private.json'));C=json.load(open(d/'geometry-1091-private.json'));report=json.load(open(src/'report-1101-public.json'));eligible={r['objectId']:r for r in report['objects'] if r['eligible']};V=[q for q in json.load(open(s/'views-1016-private.json')) if q['role']=='train'];H,W=V[0]['shape'];F=V[0]['F']
for q in V:
 a=np.asarray(Image.open(src/(q['name']+'-1101-rgba-private.png')).convert('RGBA'),dtype='f4')/255.;q['rgb']=a[...,:3];q['a']=a[...,3];D=np.load(src/(q['name']+'-1101-visibility-private.npz'));q['id']=D['ids'];q['radial']=D['radial'];q['C']=np.asarray(q['C'],'f4');q['R']=np.asarray(q['R'],'f4')
# Use masked lag autocorrelation for repeated floor and bay pitch. A spectral
# peak is accepted only with enough overlapping measured texels and contrast.
def period(gray,m,axis,lo,hi):
 a=gray-gaussian_filter(gray,3);a=np.where(m,a,0);var=float(np.mean(a[m]**2)) if m.any() else 0
 if var<.0003:return 0,0.
 scores=[]
 for k in range(lo,hi+1):
  a0=np.take(a,np.arange(a.shape[axis]-k),axis=axis);a1=np.take(a,np.arange(k,a.shape[axis]),axis=axis);m0=np.take(m,np.arange(m.shape[axis]-k),axis=axis);m1=np.take(m,np.arange(k,m.shape[axis]),axis=axis);ok=m0&m1
  if ok.sum()<max(80,m.sum()*.085):scores.append(-1.);continue
  x=a0[ok];y=a1[ok];scores.append(float(np.sum(x*y)/max(1e-6,np.sqrt(np.sum(x*x)*np.sum(y*y)))))
 peaks=[]
 for i,x in enumerate(scores):
  if i>0 and i<len(scores)-1 and x>=scores[i-1] and x>=scores[i+1]:peaks.append((x,i+lo))
 if not peaks:return 0,0.
 score,k=max(peaks)
 if score<.22:return 0,score
 return int(k),float(score)
rows=[];thumbs=[]
for i,info in eligible.items():
 o=C.get(str(i),G[i]);pts=np.asarray(o['V'],dtype='f4');center=pts.mean(0)
 for fi,face in enumerate(o['F']):
  a=pts[face];h=np.ptp(a[:,1]);
  if len(face)!=4 or h<5:continue
  # Actual box-like facade quad from authoritative mesh corners. Bottom and
  # top vertices preserve possible small roof slope; map bilinear surface.
  order=np.argsort(a[:,1]);low=a[order[:2]];high=a[order[2:]];O=low[0];U=low[1]-low[0];L=np.linalg.norm(U);ifbad=L<1.1
  if ifbad:continue
  if np.linalg.norm(high[0,[0,2]]-low[0,[0,2]])>np.linalg.norm(high[1,[0,2]]-low[0,[0,2]]):high=high[::-1]
  # Guard nonvertical or malformed mesh faces; exact quad only.
  if max(np.linalg.norm(high[0,[0,2]]-low[0,[0,2]]),np.linalg.norm(high[1,[0,2]]-low[1,[0,2]]))>.8:continue
  N=np.cross(U,high[0]-O);N/=max(np.linalg.norm(N),1e-8)
  if np.dot(a.mean(0)-center,N)<0:N=-N
  if max(np.dot(q['C']-a.mean(0),N)/max(np.linalg.norm(q['C']-a.mean(0)),1e-8) for q in V)<.24:continue
  res=3.;Wt=min(384,max(24,int(L*res)));Ht=min(560,max(48,int(h*res)));u,v=np.meshgrid((np.arange(Wt)+.5)/Wt,(np.arange(Ht)+.5)/Ht);pos=(1-v[...,None])*(low[0]+u[...,None]*(low[1]-low[0]))+v[...,None]*(high[0]+u[...,None]*(high[1]-high[0]));A=[];M=[];Wg=[];geom=[]
  for q in V:
   r=(pos-q['C'])@q['R'].T;z=r[...,2];uv=r[...,:2]/np.maximum(z[...,None],.001)*F+[W/2,H/2];xx=np.clip(np.rint(uv[...,0]-.5),0,W-1).astype('i4');yy=np.clip(np.rint(uv[...,1]-.5),0,H-1).astype('i4');inside=(z>100)&(uv[...,0]>=.5)&(uv[...,0]<W-.5)&(uv[...,1]>=.5)&(uv[...,1]<H-.5);dist=np.linalg.norm(r,axis=-1);facing=np.sum((q['C']-pos)*N,axis=-1)/np.maximum(dist,.001);vis=inside&(facing>.2)&(q['id'][yy,xx]==i)&(np.abs(q['radial'][yy,xx]-dist)<np.maximum(3,.008*dist));c=cv2.remap(q['rgb'],uv[...,0].astype('f4')-.5,uv[...,1].astype('f4')-.5,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT);alpha=cv2.remap(q['a'],uv[...,0].astype('f4')-.5,uv[...,1].astype('f4')-.5,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT);valid=vis&(alpha>.32);A.append(c);M.append(valid);geom.append(vis);Wg.append(np.where(valid,alpha*np.maximum(facing,.1)/(np.maximum(dist/600,.1)**1.4),0))
  A=np.stack(A);M=np.stack(M);weight=np.stack(Wg);visible=np.stack(geom).any(0);visN=int(visible.sum());obs=M.any(0);count=int(obs.sum());cov=count/max(visN,1)
  if count<750 or visN<1000 or cov<.48:continue
  # Primary camera fixed across face, avoid adjacent-pixel source switching
  # wherever same camera observed support; choose strongest alternate only at holes.
  j=int(np.argmax(weight.sum((1,2))));best=np.argmax(weight,0);idx=np.where(M[j],j,best);Y,X=np.indices(obs.shape);rgb=A[idx,Y,X];m=obs
  # Smooth only seam pixels where source changes and alternate agrees in color.
  avg=(A*weight[...,None]).sum(0)/np.maximum(weight.sum(0)[...,None],1e-6);dis=np.mean(np.abs(avg-rgb),-1);rgb=np.where((m&(dis<.04)&~M[j])[...,None],.7*rgb+.3*avg,rgb)
  gray=rgb.mean(-1);px,cx=period(gray,m,1,max(2,int(1.6*Wt/L)),min(Wt//3,max(3,int(6.0*Wt/L))));py,cy=period(gray,m,0,max(3,int(2.6*Ht/h)),min(Ht//3,max(4,int(5.6*Ht/h))))
  # Complete only source-visible internal holes within 5 metres of a qualified
  # measured sample. Source-supported periodic phase synthesis if both axes
  # reliable; otherwise low-frequency same-face material tint, not invented windows.
  dist,near=distance_transform_edt(~m,return_indices=True,sampling=(h/Ht,L/Wt));fill=(~m)&visible&(dist<5.0);filled=rgb[tuple(near)].copy();method='nearby same-facade material color (inferred)'
  # Weighted low-frequency local color; texture transfer limited to a measured
  # phase motif, never stretches a lamp or source sky into a new structure.
  sig=max(2.,min(13.,res*1.8));sm=gaussian_filter(rgb*m[...,None],(sig,sig,0))/np.maximum(gaussian_filter(m.astype('f4'),sig)[...,None],.0001);fallback=np.where((gaussian_filter(m.astype('f4'),sig)>.025)[...,None],sm,filled)
  if px>0 and py>0:
   phase=(Y%py)*px+(X%px);K=px*py;cnt=np.bincount(phase[m],minlength=K);resid=rgb-sm;motif=np.zeros((K,3),'f4')
   for ch in range(3):motif[:,ch]=np.bincount(phase[m],weights=resid[...,ch][m],minlength=K)/np.maximum(cnt,1)
   okPhase=cnt[phase]>=3;detail=motif[phase];fallback=np.clip(fallback+np.where(okPhase[...,None],detail*.8,0),0,1);method='same-face observed phase motif plus local tint (inferred)'
  result=np.where(m[...,None],rgb,np.where(fill[...,None],fallback,0));# use full opacity source interior; inferred fades by distance
  wa=np.minimum(cv2.distanceTransform(m.astype('u1'),cv2.DIST_L2,3)/1.7,1.);wa=np.where(m,np.maximum(wa,.75),0.);inferAlpha=np.where(fill,.68*np.clip(1-dist/5,0,1),0.);alpha=np.maximum(wa,inferAlpha);rgba=np.concatenate([result,alpha[...,None]],-1);name=f'{i:03d}-face-{fi}-1105-rgba-private.png';Image.fromarray(np.uint8(np.clip(rgba[::-1]*255,0,255))).save(out/name)
  rec={'object':o['object'],'objectId':i,'face':fi,'vertexIndices':[int(v) for v in face],'cornersWorld':[low[0].tolist(),low[1].tolist(),high[1].tolist(),high[0].tolist()],'sizeM':[float(L),float(h)],'shape':[Ht,Wt],'visibleTexels':visN,'observedTexels':count,'inferredTexels':int(fill.sum()),'visibleObservedFraction':cov,'primaryTraining':V[j]['name'],'horizontalPitchM':float(px*L/Wt) if px else None,'verticalPitchM':float(py*h/Ht) if py else None,'periodScores':[float(cx),float(cy)],'inferredMethod':method,'texture':name};rows.append(rec)
  if len(thumbs)<30:
   im0=np.uint8(np.clip(rgb*255,0,255));im0[~m]=0;im1=np.uint8(result*255);im1[fill]=(im1[fill]*.7+np.array([65,130,225])*.3).astype('u1');thumbs.append((i,fi,im0,im1,cov))
 print(i,len([q for q in rows if q['objectId']==i]),flush=True)
summary={'faces':rows,'qualifiedFaces':len(rows),'qualifiedObjects':len(set(q['objectId'] for q in rows)),'observedTexels':sum(q['observedTexels'] for q in rows),'inferredTexels':sum(q['inferredTexels'] for q in rows),'phaseMotifFaces':sum(q['horizontalPitchM'] is not None and q['verticalPitchM'] is not None for q in rows),'limits':'Virtual rectification of same native training-source appearance on corrected modeled facade, cross-supported pixel alpha only. Internal unobserved material completion is explicitly inferred using local color or same-face repeated motif, not measured facade geometry or texture. No holdout training. Actual render comparison required.'};(out/'report-1105-private.json').write_text(json.dumps(summary,indent=2));(out/'report-1105-public.json').write_text(json.dumps({k:v for k,v in summary.items() if k!='faces'},indent=2));print({k:v for k,v in summary.items() if k!='faces'},flush=True)
proof=Image.new('RGB',(4*230,((len(thumbs)+1)//2)*250),'#222');dr=ImageDraw.Draw(proof);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',14)
for i,(obj,fi,a,b,cov) in enumerate(thumbs):
 for j,A in enumerate([a,b]):
  I=Image.fromarray(A[::-1]);I.thumbnail((225,225));x=(i%2*2+j)*230;y=i//2*250;proof.paste(I,(x,y));dr.text((x+3,y+227),f'{obj}:{fi} '+('observed' if j==0 else 'blue inferred')+f' {cov:.0%}',font=font,fill='white')
proof.save(out/'proof-1105-private.jpg',quality=90)
