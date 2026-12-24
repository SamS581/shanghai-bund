"""Private night textures on common measured-geometry mesh. Source frames
frozen TRAIN only. The angular correction is fitted on training roof marks,
not on held-out images. Measured near geometry prevents façade occlusions
from being baked onto upper towers. Reports only aggregates for publication.
"""
exec(open('audit_night_structure_355.py').read().split('views=json.load')[0])
import struct, warnings
from scipy.spatial import cKDTree
d=np.load("night-union-mesh-364/geometry.npz");P=np.ascontiguousarray(d["vertices"],"f4");F=np.ascontiguousarray(d["triangles"],"u4");O=np.asarray(json.load(open(root/'manifest.json'))['worldOriginM']);corr=json.load(open(out/'camera-correction-private.json'));E=Rotation.from_rotvec(corr['rotvec']).as_matrix();V=len(P);G=d['group'];dusk=d['rgb'];out=Path('night-union-projection-364');out.mkdir(exist_ok=True);rows=[];sources=[];samples=[];weights=[];rgb0=np.ones_like(P,'f4')
def camera(v):
 return np.asarray(v['cameraWorldM']),Rotation.from_quat(np.asarray(v['quatWXYZ'])[[1,2,3,0]]).as_matrix(),np.asarray(v['K'])
def correct(v):
 b=dict(v);C,R,K=camera(v);b['quatWXYZ']=Rotation.from_matrix(E@R).as_quat()[[3,0,1,2]].tolist();return b
def project(Q,v):
 C,R,K=camera(v);pc=(Q-C)@R.T;z=pc[:,2];ux=(pc[:,0]/z*K[0,0]+K[0,2]).astype('f4');uy=(pc[:,1]/z*K[1,1]+K[1,2]).astype('f4');return ux,uy,z
def sample(im,u,v):
 return np.concatenate([cv2.remap(im,u[i:i+16000,None],v[i:i+16000,None],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)[:,0] for i in range(0,len(u),16000)])
for j,v in enumerate(corr['train']):
 assert v['role']=='train';W,H=v['size'];C,R,K=camera(v);dep,_,pr=raster(P,F,rgb0,v);mask=np.isfinite(dep);photo=np.array(Image.open(root/'train/images'/v['name']).convert('RGB'));broad=np.asarray(Image.open(root/'train/masks'/(v['name']+'.png')))>0
 M=np.load(f'private-night-stereo/depth-{j}.npz');x0,y0,x1,y1=M['roi'];s=800/max(W,H);w,h=round(W*s),round(H*s);near=np.full((h,w),100000.,'f4');ok=M['valid']&(M['agree']>=2);near[y0:y1,x0:x1][ok]=M['depth'][ok];near=cv2.resize(near,(W,H),interpolation=cv2.INTER_NEAREST);tol=np.maximum(35,np.where(mask,dep,0)*.055);direct=mask&(near<100000)&(abs(near-dep)<tol)&broad;occ=mask&(near<dep-tol);valid=mask&(cv2.dilate(np.uint8(direct),np.ones((5,5),np.uint8))>0)&broad&~occ
 # Keep only geometry-confirmed projected pixels; no background alpha.
 code=np.zeros((H,W),'u2');code[valid]=np.rint(np.clip(dep[valid]/2400,0,1)*65535).astype('u2');name='night-union-source-%02d'%j
 Image.fromarray(np.dstack([photo,np.uint8(valid)*255]),'RGBA').save(out/(name+'.webp'),quality=96,method=2);Image.fromarray(np.dstack([np.uint8(code>>8),np.uint8(code),np.zeros(code.shape,'u1'),np.uint8(valid)*255]),'RGBA').save(out/(name+'-depth.png'),compress_level=3)
 row={'id':name,'colorFile':name+'.webp','depthFile':name+'-depth.png','cameraWorldM':C.tolist(),'rotationWorldToCamera':R.tolist(),'translationLocal':(-R@(C-O)).tolist(),'intrinsicsNormalized':[K[0,0]/W,K[1,1]/H,(K[0,2]+.5)/W,(K[1,2]+.5)/H],'geometryPixels':int(mask.sum()),'supportedPixels':int(valid.sum()),'closerStereoExcluded':int(occ.sum())};rows.append(row);im=photo.astype('f4')/255;sources.append((v,im,np.where(valid,dep,0),valid));u,y,z=pr.T;ix=np.clip(np.rint(u).astype(int),0,W-1);iy=np.clip(np.rint(y).astype(int),0,H-1);good=(u>=0)&(y>=0)&(u<W)&(y<H)&valid[iy,ix]&(abs(dep[iy,ix]-z)<np.maximum(8,z*.012));samples.append(sample(im,u,y));weights.append(good.astype('f4'));print(j,row['supportedPixels'],row['closerStereoExcluded'],flush=True)
A=np.stack(samples);W=np.stack(weights);count=W.sum(0);observed=count>=2;avg=(A*W[...,None]).sum(0)/np.maximum(count[:,None],1);dev=np.abs(A-avg).mean(-1);rw=W*np.exp(-(dev/.16)**2);rgb=(A*rw[...,None]).sum(0)/np.maximum(rw.sum(0)[:,None],1e-6)
for g in np.unique(G):
 good=(G==g)&observed;miss=(G==g)&~observed
 if not good.any():good=(G==g)&(count>0)
 if good.any():
  ids=np.flatnonzero(good);Q=P.copy();Q[:,1]*=2;rgb[miss]=rgb[ids[cKDTree(Q[ids]).query(Q[miss])[1]]]
 else:rgb[miss]=dusk[miss]*.25
rgb=np.ascontiguousarray(np.clip(rgb,0,1),'f4');np.savez_compressed(out/'model-private.npz',vertices=P,triangles=F,rgb=rgb,group=G,observed=observed,sourceCounts=count)
with (out/'night-union-facades-364.bin').open('wb') as b:b.write(struct.pack('<II',V,F.size));b.write(P.astype('<f4').tobytes());b.write(rgb.astype('<f4').tobytes());b.write(F.astype('<u4').tobytes())
meta={'source':'Owner-authorized private 2025 nighttime training captures. Union of common dusk planes and night-specific measured map-oriented 3D patches; angular calibration refined from TRAIN only.','origin':O.tolist(),'maxDepthM':2400,'maxSourcesResident':3,'sources':rows,'limits':'Actual training colors only where direct metric depth agrees with the plane or within two pixels of confirmed support. Bound closer stereo measurements. No holdout pixels included in texture.'};(out/'projection-private.json').write_text(json.dumps(meta,indent=2))
# Whole-photo holdout evaluation, fixed geometric interior plus original static mask.
hr=Path('private-night-holdout');holds=json.load(open(hr/'manifest.json'))['views'];results=[];grid=Image.new('RGB',(1260,2*385),'#151515');draw=ImageDraw.Draw(grid)
for j,v0 in enumerate(holds):
 assert v0['role']=='holdout';v=correct(v0);WW,HH=v['size'];C,R,K=camera(v);dep,baked,pr=raster(P,F,rgb,v);mask=np.isfinite(dep);ref=np.array(Image.open(hr/'holdout/images'/v['name']).convert('RGB')).astype('f4')/255;hs=np.asarray(Image.open(hr/'holdout/masks'/(v['name']+'.png')))>0;yy,xx=np.where(mask);ray=np.stack([(xx-K[0,2])/K[0,0],(yy-K[1,2])/K[1,1],np.ones_like(xx)],-1)@R;world=ray*dep[yy,xx,None]+C;cols=[];ws=[]
 for vv,im,dd,valid in sorted(sources,key=lambda q:np.linalg.norm(np.asarray(q[0]['cameraWorldM'])-C))[:3]:
  u,y,z=project(world,vv);h,w=dd.shape;ix=np.clip(np.rint(u).astype(int),0,w-1);iy=np.clip(np.rint(y).astype(int),0,h-1);ok=(u>=0)&(y>=0)&(u<w)&(y<h)&valid[iy,ix]&(abs(dd[iy,ix]-z)<np.maximum(8,z*.012));cols.append(sample(im,u,y));ws.append(ok.astype('f4')/(1+np.linalg.norm(np.asarray(vv['cameraWorldM'])-C)/30))
 A=np.stack(cols);W=np.stack(ws);best=A[np.argmax(W,0),np.arange(len(xx))];wt=W*(1-np.clip((np.abs(A-best).mean(-1)-.04)/.18,0,1));good=wt.sum(0)>0;pred=baked.copy();pred[yy[good],xx[good]]=(A*wt[...,None]).sum(0)[good]/wt.sum(0)[good,None];interior=(cv2.erode(np.uint8(mask),np.ones((5,5),np.uint8))>0)&hs;baseline=float(np.abs(baked-ref)[interior].mean());candidate=float(np.abs(pred-ref)[interior].mean());results.append({'holdoutOrdinal':j,'fixedInteriorPixels':int(interior.sum()),'bakedMAE':baseline,'projectedMAE':candidate,'photoSupportFraction':float(good.mean())});box=(xx.min()-20,yy.min()-20,xx.max()+21,yy.max()+21)
 for k,(img,label) in enumerate([(ref,'Withheld photograph'),(np.where(mask[...,None],baked,.1),'Baked night vertex colors'),(np.where(mask[...,None],pred,.1),'Projected night surface')]):
  a=Image.fromarray(np.uint8(np.clip(img,0,1)*255)).crop(box);a.thumbnail((410,330));grid.paste(a,(k*420+(420-a.width)//2,j*385+28));draw.text((k*420+5,j*385+5),label,fill='white')
 draw.text((425,j*385+365),f'Fixed interior MAE {baseline:.3f} → {candidate:.3f}',fill='white')
grid.save(out/'heldout-private.jpg',quality=93);res={'trainViews':len(rows),'vertices':V,'triangles':len(F),'actualSupportedPixels':sum(r['supportedPixels'] for r in rows),'closerStereoExcluded':sum(r['closerStereoExcluded'] for r in rows),'observedVertices':int(observed.sum()),'holdouts':results,'limits':'CPU mesh diagnostic only; independent camera color holdouts. Does not demonstrate full browser scene quality or night geometry accuracy.'};(out/'report.json').write_text(json.dumps(res,indent=2));print(res)
