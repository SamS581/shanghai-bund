"""Real 2025 owner daytime skyline texture on new wider-baseline metric depth.
Support-only geometry with bounded short-range same-photo depth completion;
no source sky/people/water projection; preserve other layers. Private assets."""
import argparse,json,struct
from pathlib import Path
import numpy as np,cv2
from PIL import Image
from scipy.ndimage import distance_transform_edt,median_filter
p=argparse.ArgumentParser();p.add_argument('dataset',type=Path);p.add_argument('depth',type=Path);p.add_argument('out',type=Path);p.add_argument('--side',type=int,default=800);a=p.parse_args();a.out.mkdir(exist_ok=True);cv2.setNumThreads(1)
m=json.load(open(a.dataset/'manifest.json'));views=[v for v in m['views'] if v['role']=='train'];O=np.array([58.79286488137843,2.0385003113340723,226.02270036709996]);sources=[]
for i,v in enumerate(views):
 q=np.load(a.depth/f'depth-{i}.npz');x0,y0,x1,y1=q['roi'];K=q['K'];R=q['R'];C=q['C'];W0,H0=v['size'];s=a.side/max(W0,H0);W,H=round(W0*s),round(H0*s)
 mask=np.array(Image.open(a.dataset/'train/masks'/(v['name']+'.png')).convert('L').resize((W,H),Image.Resampling.NEAREST))>250;im=np.array(Image.open(a.dataset/'train/images'/v['name']).convert('RGB').resize((W,H),Image.Resampling.LANCZOS))
 dep=np.zeros((H,W),np.float32);ok=np.zeros((H,W),bool);votes=np.zeros((H,W),'u1');dep[y0:y1,x0:x1]=q['depth'];ok[y0:y1,x0:x1]=q['valid'];votes[y0:y1,x0:x1]=q['agree'];ok&=mask
 if not ok.any():continue
 # Fill narrow sampling gaps only within source mask. Two confidence levels,
 # no invented building geometry beyond a 12px radius.
 dist,idx=distance_transform_edt(~ok,return_indices=True);near=dep[tuple(idx)];nearVotes=votes[tuple(idx)];local=median_filter(near,5);compatible=abs(near-local)<np.maximum(13,near*.035);rgb=im.astype('f4')/255;sky=(rgb.mean(2)>.80)&(rgb.max(2)-rgb.min(2)<.10)&~ok
 filled=mask&(dist<=12)&compatible&(nearVotes>=2)&~sky&(near>=270)&(near<2600);good=ok|filled;depth=np.where(good,near,0).astype(np.float32);depth[ok]=dep[ok];infer=good&~ok
 # Capture only connected support polygons with coherent depths.
 _,lab,st,_=cv2.connectedComponentsWithStats(good.astype('u1'));good&=(lab>0)&(st[lab,cv2.CC_STAT_AREA]>=8);depth[~good]=0;infer&=good;ok&=good
 yy,xx=np.meshgrid(np.arange(H,dtype='f4'),np.arange(W,dtype='f4'),indexing='ij');ray=np.stack([(xx-K[0,2])/K[0,0],(yy-K[1,2])/K[1,1],np.ones_like(xx)],-1)@R
 # Native 2x2 triangle lattice with explicit depth discontinuity reject.
 Y,X=np.meshgrid(np.arange(0,H,2),np.arange(0,W,2),indexing='ij');Z=depth[Y,X];use=good[Y,X];xyz=(ray[Y,X]*Z[...,None]+C-O).astype('f4');h,w=Z.shape;ids=np.arange(h*w).reshape(h,w);faces=[]
 for comb in [(ids[:-1,:-1],ids[1:,:-1],ids[:-1,1:]),(ids[:-1,1:],ids[1:,:-1],ids[1:,1:])]:
  tri=np.stack(comb,-1).reshape(-1,3);dd=Z.ravel()[tri];take=use.ravel()[tri].all(1)&((dd.max(1)-dd.min(1))<np.maximum(14,.04*dd.mean(1)));faces.append(tri[take])
 tri=np.concatenate(faces);used=np.unique(tri)
 if len(tri)<300:continue
 lut=np.full(h*w,-1,np.int32);lut[used]=np.arange(len(used));tri=lut[tri].astype('<u4');sid=f'wide-day-308-{i:02d}';mesh=sid+'.bin';color=sid+'.webp';depthFile=sid+'-depth.png'
 with open(a.out/mesh,'wb') as f:f.write(struct.pack('<II',len(used),tri.size));f.write(xyz.reshape(-1,3)[used].astype('<f4').tobytes());f.write(tri.tobytes())
 D=np.uint16(np.clip(depth/2600*65535+.5,0,65535));sigma=np.where(ok,depth*.015,depth*.032);a8=np.uint8(good)*255;rgba=np.dstack([np.uint8(D>>8),np.uint8(D),np.uint8(np.clip(sigma,0,20)),a8]);Image.fromarray(rgba).save(a.out/depthFile,compress_level=3)
 orig=Image.open(a.dataset/'train/images'/v['name']).convert('RGBA');orig.putalpha(Image.fromarray(a8).resize(orig.size,Image.Resampling.NEAREST));orig.save(a.out/color,quality=94,method=3)
 r={'id':sid,'meshFile':mesh,'colorFile':color,'depthFile':depthFile,'cameraWorldM':C.tolist(),'rotationWorldToCamera':R.tolist(),'translationLocal':(-R@(C-O)).tolist(),'intrinsicsNormalized':[float(K[0,0]/W),float(K[1,1]/H),float((K[0,2]+.5)/W),float((K[1,2]+.5)/H)],'vertices':len(used),'triangles':len(tri),'measuredPixels':int(ok.sum()),'boundedInferredPixels':int(infer.sum()),'validDepthPixels':int(good.sum()),'provenance':'owner'};sources.append(r);print({k:r[k] for k in ['id','triangles','measuredPixels','boundedInferredPixels']},flush=True)
m={'id':'wide-day-measured-308','source':'Owner-authorized private 2025 wide-baseline training views','origin':O.tolist(),'default':True,'minDepthM':270,'maxDepthM':2600,'maxSourceDistanceM':100,'sourceDistanceScale':45,'headingAware':True,'sourceLighting':'day','photoDepthBias':.13,'sources':sources,'limits':'Actual owner photographs on new independent cross-supported stereo; explicitly bounded 12px near measured depth completion. Private assets; no owner photo, per-camera coordinates or textures in public repository. Candidate requires actual WebGL independent checks.'};(a.out/'manifest.json').write_text(json.dumps(m,indent=2));rep={'sourceCount':len(sources),'triangles':sum(r['triangles'] for r in sources),'measuredPixels':sum(r['measuredPixels'] for r in sources),'boundedInferredPixels':sum(r['boundedInferredPixels'] for r in sources),'limits':m['limits']};(a.out/'report.json').write_text(json.dumps(rep,indent=2));print(rep)
