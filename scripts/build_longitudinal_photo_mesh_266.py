"""Sharp north/south actual texture projected onto multi-view measured depth
and bounded lower-center completion. Source masks remove sky/dynamic pixels;
the independent heldout benchmark is untouched."""
import json,struct,cv2,numpy as np
from pathlib import Path
from PIL import Image
from scipy.ndimage import distance_transform_edt
from reconstruct_longitudinal_stereo_252 import basis,project,W,H,F
cv2.setNumThreads(1)
out=Path('longitudinal-photo-266');out.mkdir(exist_ok=True);poses={p['id']:p for p in json.load(open('capture/poses.json'))['poses']};O=np.asarray(json.load(open('longitudinal-native-252/manifest.json'))['worldOriginM']);bank=np.load('longitudinal-bank-native-259/initial.npz')['means']+O;groups=[];report=[]
for name,heading in [('north',0),('south',180)]:
 M,rays=basis(heading);upper=Path('longitudinal-'+name+'-252');lower=Path('longitudinal-bank-'+name+'-259');rows=[]
 refs=json.load(open(upper/'report.json'))['referenceViews']
 for ref in refs:
  id=ref['id'];p=poses[id];assert p['role']=='train';C=np.asarray(p['cameraLocalM']);Q=np.asarray(p['rotationCameraToWorld'],np.float32);a=np.load(upper/(id+'-depth.npz'));b=np.load(lower/(id+'-depth.npz'))
  dep=a['depth'].copy();valid=a['valid'].copy();aY=a['world'][...,1];bY=b['world'][...,1]
  keep=((a['world'][...,2]<-225) if heading==0 else (a['world'][...,2]>315))|(a['world'][...,0]>180);valid&=keep&(aY>0)
  prefer=b['valid']&(~valid|((b['depth']<dep)&(bY<30)));dep[prefer]=b['depth'][prefer];valid|=prefer
  # Lower completion seeds must provide world-registered support. Mark them
  # inferred so cross-camera depth agreement remains the final render gate.
  pc=(bank-C)@M.T;zz=pc[:,2];u=np.rint(pc[:,0]/np.maximum(zz,.1)*F+W/2-.5).astype(int);v=np.rint(pc[:,1]/np.maximum(zz,.1)*F+H/2-.5).astype(int);good=(zz>55)&(zz<1800)&(u>=0)&(u<W)&(v>=0)&(v<H);zbuf=np.full((H,W),np.inf,np.float32);np.minimum.at(zbuf,(v[good],u[good]),zz[good]);pd=np.isfinite(zbuf);dist,idx=distance_transform_edt(~pd,return_indices=True);baseDepth=zbuf[tuple(idx)];comp=~valid&(dist<4)&np.isfinite(baseDepth);dep[comp]=baseDepth[comp]
  measured=valid.copy();valid|=comp
  lab=np.asarray(Image.open(Path('capture/train')/(id+'-labels.png')));u,v=project(rays@Q,*lab.shape[1::-1]);l=cv2.remap(lab,u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
  body=np.isin(l,[2,3,4,8,9,0,1])&(rays[...,1]>-.035)&~((l==10)|((l>=11)&(l<=18)))
  # Fill small within-silhouette gaps only, never across a class boundary or
  # onto unsupported sky. Quantified inferred coverage complements real depth.
  valid&=body;dist,idx=distance_transform_edt(~valid,return_indices=True);near=dep[tuple(idx)];same=l[tuple(idx)]==l;fill=(dist<5)&same&body&~valid;dep[fill]=near[fill];valid|=fill;valid&=(dep>50)&(dep<1800)
  # Recover coherent silhouette interiors for building-class fragments. Each
  # support point is itself geometrically observed or bounded prior completion.
  # Only fill within the same connected semantic component, using an
  # interpolated inverse depth with local depth range and uncertainty bounds.
  from scipy.spatial import cKDTree
  ncomp,ccmap,stats,_=cv2.connectedComponentsWithStats(np.uint8(l==2),8)
  expanded=np.zeros_like(valid)
  for ic in range(1,ncomp):
   if stats[ic,4]<24:continue
   component=ccmap==ic;support=valid&component
   sy,sx=np.where(support);fy,fx=np.where(component&body&~valid)
   if len(sy)<10 or not len(fy):continue
   sd=dep[sy,sx]
   dm,ii=cKDTree(np.c_[sy,sx]).query(np.c_[fy,fx],k=min(6,len(sy)),workers=1);dd=sd[ii];radius=np.minimum(22.,np.maximum(10.,np.median(sd)*.04))
   # Reject gaps spanning distinct façades with substantially different depths.
   coarse=np.median(dd,1);rel=(dd.max(1)-dd.min(1))/np.maximum(coarse,1)
   keep=(dm[:,0]<radius)&(dm[:,-1]<radius*1.5)&(rel<.12)
   if keep.any():
    weight=1/(.5+dm[keep]**2);pr=(weight/dd[keep]).sum(1)/weight.sum(1);dep[fy[keep],fx[keep]]=1/pr;expanded[fy[keep],fx[keep]]=True
  valid|=expanded
  # Enforce physical world positions outside the walking interval or across
  # river, not a floating 2D postcard of the near sidewalk.
  xyz=C+rays*dep[...,None];valid&=(((xyz[...,2]<-225) if heading==0 else (xyz[...,2]>315))|(xyz[...,0]>180))&(xyz[...,1]>-5.2)&(xyz[...,1]<280)
  # Avoid rasterizing massive geometry. Two-pixel grid, connect only
  # adjacent supported surfaces with bounded spatial depth jump.
  ds=2;iv=np.arange(H//ds)*ds;jv=np.arange(W//ds)*ds;Y,X=np.meshgrid(iv,jv,indexing='ij');rr,cc=Y.ravel(),X.ravel();P=xyz[rr,cc]-O;V=valid[rr,cc];Z=dep[rr,cc];n0=len(P);idxs=np.arange(n0).reshape(H//ds,W//ds);k0,k1,k2,k3=idxs[:-1,:-1].ravel(),idxs[:-1,1:].ravel(),idxs[1:,:-1].ravel(),idxs[1:,1:].ravel();tri=np.concatenate([np.c_[k0,k2,k1],np.c_[k1,k2,k3]]);z3=Z[tri];good=V[tri].all(1)&((z3.max(1)-z3.min(1))<np.maximum(8.,.035*z3.min(1)));tri=tri[good];used=np.unique(tri);remap=np.full(n0,-1,np.int32);remap[used]=np.arange(len(used));tri=remap[tri].astype('<u4');P=P[used].astype('<f4');mesh=f'long266-{name}-{id}.bin';
  with open(out/mesh,'wb') as f:f.write(struct.pack('<II',len(P),tri.size));P.tofile(f);tri.tofile(f)
  # Depth packed in RG uint16, blue indicates inferred support uncertainty.
  zz=np.rint(np.clip(dep/1800,0,1)*65535).astype(np.uint16);imD=np.dstack([(zz>>8).astype(np.uint8),(zz&255).astype(np.uint8),np.where(measured,1,np.where(expanded,16,12)).astype(np.uint8),np.uint8(valid)*255]);df=f'long266-{name}-{id}-depth.png';Image.fromarray(imD).save(out/df,compress_level=4)
  Sx,Sy=1536,1024;Xh,Yh=np.meshgrid((np.arange(Sx,dtype=np.float32)+.5-Sx/2)/(F*2),(np.arange(Sy,dtype=np.float32)+.5-Sy/2)/(F*2));rh=M[2]+Xh[...,None]*M[0]+Yh[...,None]*M[1];rgb=np.asarray(Image.open(Path('full-originals')/(id+'.jpg')).convert('RGB'));u,v=project(rh@Q,*rgb.shape[1::-1]);rgb=cv2.remap(rgb,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);alpha=cv2.resize(valid.astype(np.uint8),(Sx,Sy),interpolation=cv2.INTER_NEAREST)>0;rgba=np.dstack([rgb,alpha.astype(np.uint8)*255]);cf=f'long266-{name}-{id}-color.webp';Image.fromarray(rgba).save(out/cf,quality=91,method=3)
  row={'id':id+'-'+name,'cameraWorldM':C.tolist(),'rotationWorldToCamera':M.tolist(),'translationLocal':(-M@(C-O)).tolist(),'intrinsicsNormalized':[F/W,F/H,.5,.5],'meshFile':mesh,'colorFile':cf,'depthFile':df,'triangles':len(tri),'measuredPixels':int((valid&measured).sum()),'inferredPixels':int((valid&~measured).sum())};rows.append(row);print(name,id,len(tri),row['measuredPixels'],row['inferredPixels'],flush=True)
 groups.append({'id':name,'default':True,'origin':O.tolist(),'maxDepthM':1800,'minDepthM':50,'maxSourceDistanceM':65,'inferredAlternateLighting':True,'multiSourceFill':True,'sources':rows});report.append({'heading':heading,'triangles':sum(r['triangles'] for r in rows),'measuredPixels':sum(r['measuredPixels'] for r in rows),'inferredPixels':sum(r['inferredPixels'] for r in rows),'views':len(rows)})
json.dump(groups,open(out/'manifest.json','w'),indent=2);json.dump({'source':'andreymaznyak / Mapillary CC BY-SA 4.0 training panoramas only','directions':report,'limits':'Measured source camera meshes with bounded inferred lower bank/edge interpolation. Actual hi-res source color, never fixed panoramic billboard. Novel-view consistency checked by depth projection. No holdout imagery used.'},open(out/'report.json','w'),indent=2);print(report)
