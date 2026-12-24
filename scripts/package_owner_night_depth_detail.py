"""Pack actual measured owner-night stereo mesh proxies and permitted
training photographs. Depth and agreement from independent source views,
not the learned expected-depth approximation. Keep raw imagery private."""
import argparse,json,struct
from pathlib import Path
import cv2,numpy as np
from PIL import Image
def main():
 p=argparse.ArgumentParser();p.add_argument('dataset',type=Path);p.add_argument('measured',type=Path);p.add_argument('tight',type=Path);p.add_argument('out',type=Path);p.add_argument('--stride',type=int,default=2);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);cv2.setNumThreads(1)
 m=json.load(open(a.dataset/'manifest.json'));O=np.array(m['worldOriginM']);views=[v for v in m['views'] if v['role']=='train'];hold={v['photoId'] for v in m['views'] if v['role']=='holdout'};sources=[]
 for i,v in enumerate(views):
  id=v['photoId'];assert id not in hold;d=np.load(a.measured/f'depth-{i}.npz');x0,y0,x1,y1=d['roi'];K=d['K'];R=d['R'];C=d['C'];W0,H0=v['size'];W,H=round(W0*800/max(W0,H0)),round(H0*800/max(W0,H0))
  depth=np.zeros((H,W),np.float32);sigma=np.zeros_like(depth);op=np.zeros_like(depth);valid=d['valid']&(d['agree']>=1)&(d['depth']<2048)&(d['depth']>150)
  depth[y0:y1,x0:x1]=np.where(valid,d['depth'],0);sigma[y0:y1,x0:x1]=np.where(valid,d['depth']*np.where(d['agree']>=2,.018,.035),0);op[y0:y1,x0:x1]=valid
  # Source color mask retains the measured static silhouette only.
  mask=Image.open(a.tight/'train/masks'/(v['name']+'.png')).convert('L');small=np.asarray(mask.resize((W,H),Image.Resampling.BOX))>250;good=(op>.5)&small
  yy,xx=np.meshgrid(np.arange(y0,y1,a.stride),np.arange(x0,x1,a.stride),indexing='ij');Z=depth[yy,xx];ok=good[yy,xx];ray=np.stack([(xx-K[0,2])/K[0,0],(yy-K[1,2])/K[1,1],np.ones_like(xx)],-1);xyz=((ray*Z[...,None])@R+C-O).astype(np.float32);h,w=Z.shape;ids=np.arange(h*w).reshape(h,w);faces=[]
  for q in [(ids[:-1,:-1],ids[1:,:-1],ids[:-1,1:]),(ids[:-1,1:],ids[1:,:-1],ids[1:,1:])]:
   tri=np.stack(q,-1).reshape(-1,3);dd=Z.ravel()[tri];use=ok.ravel()[tri].all(1)&((dd.max(1)-dd.min(1))<np.maximum(10,dd.mean(1)*.04));faces.append(tri[use])
  face=np.concatenate(faces);used=np.unique(face);lut=np.full(h*w,-1,np.int32);lut[used]=np.arange(len(used));face=lut[face].astype('<u4');assert len(face)>100
  sid='owner-night-'+str(i);meshFile=sid+'-mesh.bin';colorFile=sid+'-photo.webp';depthFile=sid+'-depth.png'
  with (a.out/meshFile).open('wb') as fp:fp.write(struct.pack('<II',len(used),face.size));fp.write(xyz.reshape(-1,3)[used].astype('<f4').tobytes());fp.write(face.tobytes())
  code=np.uint16(np.clip(depth/2048.*65535+.5,0,65535));rgba=np.dstack([np.uint8(code>>8),np.uint8(code),np.uint8(np.clip(sigma/128.*255+.5,0,255)),np.uint8(op*255+.5)]);Image.fromarray(rgba,'RGBA').save(a.out/depthFile,compress_level=2)
  im=Image.open(a.dataset/'train/images'/v['name']).convert('RGBA');im.putalpha(mask);im.save(a.out/colorFile,quality=95,method=3)
  sources.append({'id':sid,'meshFile':meshFile,'colorFile':colorFile,'depthFile':depthFile,'cameraWorldM':C.tolist(),'rotationWorldToCamera':R.tolist(),'translationLocal':(-R@(C-O)).tolist(),'intrinsicsNormalized':[float(K[0,0]/W),float(K[1,1]/H),float((K[0,2]+.5)/W),float((K[1,2]+.5)/H)],'vertices':len(used),'triangles':len(face),'validDepthPixels':int(good.sum())})
  print(sid,len(face),flush=True)
 report={'source':'Owner-authorized 2025 night boat photographs, private','worldOriginM':O.tolist(),'sources':sources,'directionSensitive':True,'maxSourceDistanceM':450,'depthEncoding':{'maxM':2048,'sigmaMaxM':128,'alpha':'cross-supported measured depth'},'limits':'Measured depth proxies from seven training perspectives, not surveyed absolute geometry. Distinct source color and depth agreement required. No holdout photo included. Local angular coverage and actual lighting change constrain validity; do not distribute private media publicly.'};(a.out/'owner-night-detail-manifest.json').write_text(json.dumps(report,indent=2));print({'sources':len(sources),'triangles':sum(q['triangles'] for q in sources)},flush=True)
if __name__=='__main__':main()
