"""Fixed two-face architectural texture candidate from three full native
2026 training photographs. Street roof geometry 1217 frozen. Small
roof-corner correspondence correction per camera; only upper unobstructed
facade areas accepted, corroboration from two photos. No holdout pixels."""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter,minimum_filter
p=Path('quality-pilot-387');d=p/'north-context-mapillary-1214';out=d/'facade-1237';out.mkdir(exist_ok=True)
D=json.load(open(d/'manifest-1216-private.json'))[:3];C={q['id']:q['metadata'] for q in json.load(open(d/'camera-calibration-1216-private.json'))};r=json.load(open(d/'roof-1217-private.json'));corn=np.array(r['worldCorners']);obs=np.array(r['observations'])[:3];sources=[]
for q in D:
 c=C[q['id']];lon,lat=c['computed_geometry']['coordinates'];O=np.array([(lon-121.48613468)*95183.2,c.get('computed_altitude',1.6),(31.23969986-lat)*111324.7]);R=cv2.Rodrigues(np.array(c['computed_rotation'],'f8'))[0]@np.array([[1,0,0],[0,0,-1],[0,1,0]]);f,k1,k2=c['camera_parameters'];im=np.array(Image.open(d/(q['id']+'-native.jpg')).convert('RGB'),'f4')/255;H,W=im.shape[:2];sources.append((q['id'],O,R,f,k1,k2,im))
def project(P,s):
 _,O,R,f,k1,k2,im=s;H,W=im.shape[:2];v=(P-O)@R.T;u=v[...,:2]/np.maximum(v[...,2,None],.1);r2=np.sum(u*u,axis=-1);u*= (1+k1*r2+k2*r2*r2)[...,None];return u*max(W,H)*f+[W/2,H/2],v[...,2]
coverage=[];tiles=[];alignments=[]
for name,ix,ppm in [('front',[0,1],6),('right',[1,2],4)]:
 A,B=corn[ix];L=float(np.linalg.norm(B-A));h=float(A[1]-(-3.4));W=int(np.ceil(L*ppm));H=int(np.ceil(h*ppm));u=(np.arange(W)+.5)/W;v=(np.arange(H)+.5)/H;U,V=np.meshgrid(u,v);P=A[None,None,:]*(1-U[...,None])+B[None,None,:]*U[...,None];P[...,1]=A[1]-h*V
 colors=[];valid=[]
 for i,s in enumerate(sources):
  uv,z=project(P,s);topPix,_=project(corn[ix],s);srcW=s[-1].shape[1];delta=obs[i,ix]*srcW/1024-topPix;uv+=delta[0]*(1-U[...,None])+delta[1]*U[...,None]
  img=s[-1];hh,ww=img.shape[:2];ok=(z>1)&(uv[...,0]>1)&(uv[...,0]<ww-2)&(uv[...,1]>1)&(uv[...,1]<hh-2)
  # Lower trees/road and roof boundary are not reliable. Manual building visible
  # section cropping only, independent whole-photo reserve untouched.
  ok&=(P[...,1]>25)&(P[...,1]<A[1]-.9)&(U>.015)&(U<.985)
  a=cv2.remap(img,uv[...,0].astype('f4'),uv[...,1].astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
  # Sky-blue vs neutral limestone/window appearance, exclude green foliage.
  ok&=~((a[...,2]>a[...,0]+.22)&(a[...,2]>a[...,1]+.06));ok&=~((a[...,1]>a[...,0]+.12)&(a[...,1]>a[...,2]+.1))
  colors.append(a);valid.append(ok)
 c=np.asarray(colors);m=np.asarray(valid)
 # Two independently rectified source patches should agree structurally.
 # ECC affine registration constrained to modest world-UV displacement;
 # this compensates provider pose / manual corner uncertainty without
 # freely warping individual windows. The closest source remains fixed.
 ref=cv2.cvtColor(c[2],cv2.COLOR_RGB2GRAY);warps=[]
 for i in range(2):
  gray=cv2.cvtColor(c[i],cv2.COLOR_RGB2GRAY);mask=(m[i]&m[2]).astype('u1')*255;er0=float(np.abs(gray-ref)[mask>0].mean());warp=np.eye(2,3,dtype='f4');ok=False;cc=None
  for kind in [cv2.MOTION_AFFINE,cv2.MOTION_TRANSLATION]:
   try:
    ww=np.eye(2,3,dtype='f4');cc,ww=cv2.findTransformECC(ref,gray,ww,kind,(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,120,1e-6),inputMask=mask,gaussFiltSize=5)
    corner=np.array([[0,H*.05,1],[W,H*.05,1],[0,H*.63,1],[W,H*.63,1]]);move=np.linalg.norm(corner@ww.T-corner[:,:2],axis=1)
    if max(move)>25 or np.linalg.det(ww[:,:2])<.81 or np.linalg.det(ww[:,:2])>1.2: continue
    v=cv2.warpAffine(c[i],ww,(W,H),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_CONSTANT);m1=cv2.warpAffine(m[i].astype('u1'),ww,(W,H),flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP)>0;valid=m1&m[2]& (mask>0)
    if valid.sum()<.70*(mask>0).sum():continue
    er1=float(np.abs(cv2.cvtColor(v,cv2.COLOR_RGB2GRAY)-ref)[valid].mean())
    if er1<er0*.96: c[i]=v;m[i]=m1;warp=ww;ok=True;break
   except cv2.error:continue
  warps.append({'source':i,'accepted':bool(ok),'warp':warp.tolist(),'priorGrayMAE':er0,'registeredGrayMAE':er1 if ok else er0,'ECC':float(cc) if cc is not None else None})
 alignments.append({'face':name,'sourceToFixedAtlasRegistration':warps})
 meds=np.array([np.median(x[ok],axis=0) for x,ok in zip(c,m)]);base=meds[2];gain=np.clip(base/np.maximum(meds,.05),.75,1.25);c=np.clip(c*gain[:,None,None,:],0,1)
 # Closest/full source #2 as sharp texture; fill from others only where two
 # color measurements corroborate. Use slightly broader low-frequency
 # agreement to tolerate residual pixels without blurring the selected source.
 smooth=np.array([gaussian_filter(x,(1.1,1.1,0)) for x in c]);count=np.zeros((H,W),'u1');best=np.full((H,W),-1,'i1')
 for i in [1,0,2]:
  compatible=np.sum(np.array([m[j]&(np.abs(smooth[i]-smooth[j]).mean(2)<.15) for j in range(3)]),axis=0)
  ok=m[i]&(compatible>=2);best[ok]=i;count=np.maximum(count,compatible.astype('u1'))
 ok=best>=0;ok=minimum_filter(ok.astype('u1'),size=3)>0;rgb=np.zeros((H,W,3),'f4')
 for i in range(3):rgb[ok&(best==i)]=c[i][ok&(best==i)]
 rgba=np.uint8(np.clip(np.concatenate([rgb,ok[...,None]],-1)*255,0,255));Image.fromarray(rgba).save(out/(name+'-rgba.png'));coverage.append({'face':name,'worldWidthM':L,'worldHeightM':h,'textureSize':[W,H],'twoViewSupportedTexels':int(ok.sum()),'fullSurfaceCoverage':float(ok.mean()),'variableExposureGain':gain.tolist(),'sourceImageIds':[s[0] for s in sources],'geometryEndpoints':corn[ix].tolist()})
 tile=Image.fromarray(rgba).convert('RGBA');bg=Image.new('RGBA',tile.size,'#222222');bg.alpha_composite(tile);bg=bg.convert('RGB');bg.thumbnail((450,600));tiles.append(bg)
proof=Image.new('RGB',(930,640),'#222');draw=ImageDraw.Draw(proof)
for i,im in enumerate(tiles):proof.paste(im,(i*465,0));draw.text((i*465+5,608),coverage[i]['face']+' | two-view supported upper wall',fill='white')
proof.save(out/'facade-1237-proof-private.jpg',quality=95);(out/'facade-1237-public.json').write_text(json.dumps({'source':'Mapillary 2026 full-resolution 4032x3024 training originals, CC BY-SA 4.0; measured street roof fit and 2D roof landmark correction with small constrained UV affine alignment on training sources only.','faces':coverage,'alignments':alignments,'limits':'Observed daytime appearance, not intrinsic measured albedo; partial upper facades only, no lower tree occlusions, no unseen faces, no independent source texture or actual test yet. No scene selection.'},indent=2));print(coverage,flush=True)
