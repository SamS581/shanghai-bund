"""Gate model-visible source radiance with real independent stereo depth
where available. Source camera and actual native RGB unchanged. Inconsistent
measured depth suppressed; unknown depth lower confidence, not fabricated.
West explicit local source sky rejection prevents painting sky on massing."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image
from scipy.ndimage import distance_transform_edt
cv2.setNumThreads(2);root=Path('quality-pilot-387');out=root/'measurement-gates-411';out.mkdir(exist_ok=True);poses={q['id']:q for q in json.load(open('capture/poses.json'))['poses']};rows=[]
for bank in ['east','west']:
 base=root/('physical-sources-406-'+bank);cfg=json.load(open(base/'manifest.json'))
 for s in cfg['sources']:
  if s['mode']!='dusk' or 'photoId' not in s:continue
  q=poses[s['photoId']];assert q['role']=='train';V=np.load(base/(s['key']+'-visibility.npz'));model=V['distance'];ID=V['objectId'];H,W=model.shape;Y,X=np.mgrid[:H,:W].astype('f4');K=s['intrinsicsNormalized'];R=np.asarray(s['rotationWorldToCamera']);ray=np.stack([((X+.5)/W-K[2])/K[0],((Y+.5)/H-K[3])/K[1],np.ones_like(X)],-1)@R;local=ray@np.asarray(q['rotationCameraToWorld']);norm=np.linalg.norm(local,axis=-1);u=(np.arctan2(local[...,0],-local[...,2])%(2*np.pi))/(2*np.pi);v=.5-np.arcsin(np.clip(local[...,1]/norm,-1,1))/np.pi
  d=np.load(Path('capture/depth',s['photoId']+'.npz'));h,w=d['shape'];ix=d['index'];dep=d['depth'];ok=(d['agree']>=2)|((d['agree']>=1)&(dep<120));valid=np.zeros(h*w,bool);D=np.zeros(h*w,'f4');valid[ix[ok]]=True;D[ix[ok]]=dep[ok];valid=valid.reshape(h,w);D=D.reshape(h,w);dist,inds=distance_transform_edt(~valid,return_indices=True);near=D[tuple(inds)]
  px=np.clip(np.rint(u*w-.5).astype(int),0,w-1);py=np.clip(np.rint(v*h-.5).astype(int),0,h-1);supported=dist[py,px]<=2.0;actual=near[py,px];tol=np.maximum(np.where(model<250,4.,22.),model*np.where(model<250,.065,.085));agree=supported&(abs(actual-model)<=tol);conflict=supported&~agree
  photo=np.asarray(Image.open(s['sourceFile']).convert('RGBA'));a=cv2.resize(photo,(W,H),interpolation=cv2.INTER_AREA);source=(a[...,3]>127)&(ID>0)
  gate=np.full((H,W),.65,'f4');gate[agree]=1;gate[conflict]=0
  nsky=0
  if bank=='west':
   L=np.asarray(Image.open(Path('capture/train',s['photoId']+'-labels.png')));lab=cv2.remap(L,(u*L.shape[1]-.5).astype('f4'),(v*L.shape[0]-.5).astype('f4'),cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
   sky=lab==10;sky=cv2.erode(sky.astype('u1'),np.ones((3,3),'u1'))>0;xn=(X+.5)/W*2-1;co=np.full((H,2,3),np.nan,'f4');A0=a[...,:3].astype('f4')
   for y in range(H):
    lo=max(0,y-2);hi=min(H,y+3);ys,xs=np.where(sky[lo:hi]);ys+=lo
    if len(xs)<20:continue
    F=np.stack([np.ones(len(xs)),xn[ys,xs]],-1);C=A0[ys,xs];k=np.ones(len(C),bool)
    for _ in range(2):
     B=np.linalg.lstsq(F[k],C[k],rcond=None)[0];err=np.max(abs(F@B-C),axis=1);k=err<max(4,np.percentile(err,85))
    co[y]=B
   if np.isfinite(co).sum()>12:
    for j in range(2):
     for c in range(3):
      z=co[:,j,c];v0=np.isfinite(z);z[:]=np.interp(np.arange(H),np.where(v0)[0],z[v0]);z[:]=cv2.GaussianBlur(z[:,None],(1,9),0).ravel()
    bg=co[:,0,None,:]+co[:,1,None,:]*xn[...,None];err=np.max(abs(A0-bg),axis=-1);skyLike=(err<9)&(Y<H*.55)&~agree;gate[skyLike]=0;nsky=int((source&skyLike).sum())
  # Conservative feather at hard depth conflicts; preserve native source
  # alpha and actual RGB for observations not rejected.
  gate=cv2.GaussianBlur(gate,(3,3),.55);g=cv2.resize(gate,photo.shape[1::-1],interpolation=cv2.INTER_LINEAR);alpha=np.uint8(np.clip(photo[...,3].astype('f4')*g,0,255));fn=out/f'{bank}-{s["key"]}-gated.png';Image.fromarray(np.dstack([photo[...,:3],alpha])).save(fn,compress_level=5);s['ungatedSourceFile']=s['sourceFile'];s['sourceFile']=str(fn)
  r={'bank':bank,'key':s['key'],'sourceAndModelPixels':int(source.sum()),'measurementSupported':int((source&supported).sum()),'consistentRealDepth':int((source&agree).sum()),'contradictedRealDepth':int((source&conflict).sum()),'extraSkyRejected':nsky,'unknownDepthWeight':.65};rows.append(r);print(r,flush=True)
 (out/(bank+'-manifest.json')).write_text(json.dumps(cfg,indent=2))
(out/'report.json').write_text(json.dumps({'sources':rows,'limits':'Real stereo depth from frozen training panoramas checked against model source-camera exact ray depth. Measurement support sparse for far city; unknown depth confidence reduced. No heldout image used.'},indent=2))
