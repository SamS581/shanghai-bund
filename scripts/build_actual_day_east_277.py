"""Transfer actual calibrated public and owner training-day photographs to
the measured dusk skyline surface depths, never using private or public
holdout color. Unobserved pixels are transparent, not guessed."""
import json,zipfile,numpy as np,cv2
from pathlib import Path
from scipy.spatial.transform import Rotation
from PIL import Image
cv2.setNumThreads(1)
out=Path('east-day-277-private');out.mkdir(exist_ok=True);m=json.load(open('day-native-248/manifest.json'));O=np.asarray(m['worldOriginM']);z=zipfile.ZipFile('Bund-Integrated-250-Compact-Playable-Preview.zip');src=json.loads(z.read('Full-scene/scene-manifest.json'))['eastPhotoSurfaces'];train=[q for q in m['views'] if q['role']=='train'];assert len(train)==21;extraRoot=Path('owner-extra-day-277-private');extras=json.load(open(extraRoot/'manifest.json'))['views'];train+=extras
Pprior=np.load('day-native-248/old-day.npz')['means'];cached=[]
for q in train:
 K=np.asarray(q['K'],np.float32);R=Rotation.from_quat(np.array(q['quatWXYZ'])[[1,2,3,0]]).as_matrix().astype(np.float32);t=np.asarray(q['translation'],np.float32);w,h=q['size'];root=extraRoot if q['photoId'].startswith('owner-extra-') else Path('day-native-248');im=np.asarray(Image.open(root/'train/images'/q['name']).convert('RGB'));mask=np.asarray(Image.open(root/'train/masks'/(Path(q['name']).stem+'.png')).convert('L'))>128
 # Existing independently measured skyline gives conservative camera-depth
 # occlusion support. We use that only as a consistency bound.
 pc=Pprior@R.T+t;dep=pc[:,2];u=np.rint((K[0,0]*pc[:,0]/np.maximum(dep,.01)+K[0,2])*0.5).astype(int);v=np.rint((K[1,1]*pc[:,1]/np.maximum(dep,.01)+K[1,2])*0.5).astype(int);ok=(dep>100)&(u>=0)&(u<w//2)&(v>=0)&(v<h//2);buf=np.full((h//2,w//2),1e6,np.float32);np.minimum.at(buf,(v[ok],u[ok]),dep[ok]);buf=cv2.erode(buf,np.ones((5,5),np.uint8));cached.append((q,K,R,t,im,mask,buf))
rows=[];S=1536
for q in src['sources']:
 id=q['id'];dep=np.asarray(Image.open(Path('east-surfaces-v3')/q['depthFile']).convert('RGBA'));depth=(dep[:,:,0].astype(np.float32)*256+dep[:,:,1])*2400/65535;valid=dep[:,:,3]>204
 # Full-resolution texture sampling, with exclusively previously measured or
 # bounded same-source depth support. Sky silhouette alpha remains fixed.
 dusk=np.asarray(Image.open(Path('east-silhouette-v4')/q['colorFile']).convert('RGBA'));v0=cv2.resize(valid.astype(np.uint8),(S,S),interpolation=cv2.INTER_NEAREST)>0;v0&=(dusk[:,:,3]>128);D=cv2.resize(depth,(S,S),interpolation=cv2.INTER_NEAREST);yy,xx=np.where(v0);dep=D[yy,xx];K=np.asarray(q['intrinsicsNormalized']);ray=np.stack([((xx+.5)/S-K[2])/K[0],((yy+.5)/S-K[3])/K[1],np.ones_like(dep)],axis=-1);R=np.asarray(q['rotationWorldToCamera'],np.float32);t=np.asarray(q['translationLocal'],np.float32);P=(ray*dep[:,None]-t)@R
 n=len(P);cp=np.zeros((n,3),np.float32);co=cp.copy();sp=cp.copy();so=cp.copy();wp=np.zeros(n,np.float32);wo=wp.copy();npub=np.zeros(n,np.uint8);nown=npub.copy();C=np.asarray(q['cameraWorldM']);actualSource=np.asarray([v['cameraWorldM'] for v,*_ in cached]); 
 for qq,K1,R1,t1,im,mask,buf in cached:
  pc=P@R1.T+t1;z1=pc[:,2];u=(K1[0,0]*pc[:,0]/np.maximum(z1,.1)+K1[0,2]);v=(K1[1,1]*pc[:,1]/np.maximum(z1,.1)+K1[1,2]);uu=np.rint(u).astype(int);vv=np.rint(v).astype(int);w,h=qq['size'];ix=np.flatnonzero((z1>130)&(uu>=1)&(uu<w-1)&(vv>=1)&(vv<h-1));ok=mask[vv[ix],uu[ix]]&(buf[vv[ix]//2,uu[ix]//2]>=z1[ix]*.88);ix=ix[ok]; 
  if len(ix)==0:continue
  # sample actual source pixels bilinearly; no source frame is baked as billboard.
  col=im[vv[ix],uu[ix]].astype(np.float32)/255
  wt=float(1/(1+np.linalg.norm(np.asarray(qq['cameraWorldM'])-C)/80))
  if qq['provenance']=='public':cp[ix]+=col*wt;sp[ix]+=col*col*wt;wp[ix]+=wt;npub[ix]+=1
  else:co[ix]+=col*wt;so[ix]+=col*col*wt;wo[ix]+=wt;nown[ix]+=1
 ap=cp/np.maximum(wp,1e-6)[:,None];ao=co/np.maximum(wo,1e-6)[:,None];dp=np.sqrt(np.maximum(sp/np.maximum(wp,1e-6)[:,None]-ap*ap,0).mean(-1));do=np.sqrt(np.maximum(so/np.maximum(wo,1e-6)[:,None]-ao*ao,0).mean(-1))
 pub=(npub>=2)&(dp<.14);own=(nown>=2)&(do<.16)
 # Harmonize broad sunny/overcast source exposure using actual jointly
 # observed training colors, not arbitrary change or withheld images.
 both=pub&own
 if both.sum()>100:
  ratio=np.clip(np.median(ap[both],0)/np.maximum(.05,np.median(ao[both],0)),.75,1.35);ao=np.clip(ao*ratio,0,1)
 col=np.where(pub[:,None],ap,ao);keep=pub|own;outRGBA=np.zeros((S,S,4),np.uint8);outRGBA[yy[keep],xx[keep],:3]=np.uint8(np.clip(col[keep],0,1)*255+.5);outRGBA[yy[keep],xx[keep],3]=255
 if keep.sum()<1500:continue
 name='day-east-277-'+id+'.webp';Image.fromarray(outRGBA).save(out/name,quality=91,method=3)
 r=dict(q);r['colorFile']=name;r['id']='day277-'+id;r['publicConsensusPixels']=int(pub.sum());r['ownerConsensusPixels']=int((own&~pub).sum());r['actualDayPixels']=int(keep.sum());rows.append(r);print(id,r['actualDayPixels'],r['publicConsensusPixels'],r['ownerConsensusPixels'],flush=True)
d={k:v for k,v in src.items() if k!='sources'};d.update(sources=rows,sourceLighting='day',default=True,photoDepthBias=.085,maxSourceDistanceM=16,inferredAlternateLighting=False,source='Public filipb CC BY-SA4.0 + owner-authorized daytime training-only projection on existing measured dusk geometry; private asset delivery only',limits='Reproject actual day textures only where at least two independent source images agree. Unobserved areas remain transparent, existing day model supplies fallback. Owner media not public.')
json.dump(d,open(out/'manifest.json','w'),indent=2);rep={'sources':len(rows),'actualDayPixels':sum(r['actualDayPixels'] for r in rows),'publicConsensusPixels':sum(r['publicConsensusPixels'] for r in rows),'ownerConsensusPixels':sum(r['ownerConsensusPixels'] for r in rows),'limits':d['limits']};json.dump(rep,open(out/'report.json','w'),indent=2);print(rep)
