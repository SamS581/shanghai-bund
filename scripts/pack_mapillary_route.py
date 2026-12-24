"""Package a 23-camera streamed 80 m route. Old captures reuse verified
RGB-D assets; new captures distribute measured stereo only plus a clearly
separate static photographic fallback. No held-out photos or provider meshes.
"""
import argparse,json
from pathlib import Path
import numpy as np,cv2
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.optimize import least_squares
from prepare_mapillary_pilot import rays,project
from dense_mapillary_pilot import remap
W,H=1024,512
def save_limited(im,path,quality=88,lossless=False):
    im.save(path,quality=quality,lossless=lossless,method=4)
    # Keep connector-sized image files without modifying the original captures.
    if not lossless:
        while path.stat().st_size>500*1024 and quality>64:
            quality-=4;im.save(path,quality=quality,method=4)
    return path.stat().st_size
def main():
 p=argparse.ArgumentParser();p.add_argument('combined',type=Path);p.add_argument('fine',type=Path);p.add_argument('coarse',type=Path);p.add_argument('ground',type=Path);p.add_argument('oldmeta',type=Path);p.add_argument('out',type=Path);p.add_argument('report',type=Path);a=p.parse_args();cv2.setNumThreads(2);a.out.mkdir(exist_ok=True,parents=True)
 poses=[q for q in json.load(open(a.combined/'poses.json'))['poses'] if q['role']=='train'];assert len(poses)==23
 old=json.load(open(a.oldmeta))['views'];oldBy={q['id']:(i,q) for i,q in enumerate(old)}
 gr=json.load(open(a.ground/'ground.json'));pa,pb,pc=gr['planeYXZ'];rgba=Image.open(a.ground/'ground.webp').convert('RGBA');save_limited(rgba,a.out/'ground.webp',quality=92)
 new=[q for q in poses if q['id'] not in oldBy];assert len(new)==13
 # Build camera-aligned depth and masks for each new source.
 views=[];railP=[];railV=[]
 for i,p in enumerate(new):
    id=p['id'];C=np.array(p['cameraLocalM'],np.float32);R=np.array(p['rotationCameraToWorld'],np.float32)
    f=np.load(a.fine/(id+'-fine.npz'));d=np.load(a.coarse/(id+'-dense.npz'));v=f['world'];k=f['lab'];hh=v[...,1]-(pa*v[...,0]+pb*v[...,2]+pc)
    ok=f['valid']&np.isin(k,[3,4,5,7])&(v[...,0]>8)&(v[...,0]<17)&(v[...,2]<-56)&(v[...,2]>-110)&(hh>.2)&(hh<4.7)
    railP.append(v[ok]);railV.append(np.full(ok.sum(),i))
    fine=cv2.resize(f['depth'],(W,H),interpolation=cv2.INTER_NEAREST);vf=cv2.resize(f['valid'].astype(np.uint8),(W,H),interpolation=cv2.INTER_NEAREST)>0
    coarse=cv2.resize(d['depth'],(W,H),interpolation=cv2.INTER_NEAREST);vc=cv2.resize(d['valid'].astype(np.uint8),(W,H),interpolation=cv2.INTER_NEAREST)>0
    dep=np.where(vf,fine,coarse);valid=vf|vc
    rgb=np.array(Image.open(a.combined/(id+'-rgb.webp')).convert('RGB'));lab=np.array(Image.open(a.combined/(id+'-labels.png')))
    dynamic=cv2.dilate(np.uint8((lab>=11)&(lab<=18)),np.ones((9,9),np.uint8));label=cv2.resize(lab,(W,H),interpolation=cv2.INTER_NEAREST);mask=cv2.resize(dynamic,(W,H),interpolation=cv2.INTER_NEAREST)==0
    mask[int(.94*H):]=False;valid&=mask&(label!=10)&(label!=255)
    world=rays(W,H)@R.T;P=C+world*dep[...,None]
    # Common floor is rendered separately; remove only near-coplanar ground.
    groundMask=np.isin(label,[0,1,9])&(abs(P[...,1]-(pa*P[...,0]+pb*P[...,2]+pc))<.16)
    valid&=~groundMask
    q=np.rint(np.log(np.clip(dep,.4,1800)/.4)/np.log(1800/.4)*65535).astype(np.uint16)
    flags=valid.astype(np.uint8)*255;encoded=np.stack([q>>8,q&255,flags],axis=-1).astype(np.uint8)
    base='north-'+id
    save_limited(Image.fromarray(encoded),a.out/(base+'-depth.webp'),lossless=True)
    small=cv2.resize(rgb,(3072,1536),interpolation=cv2.INTER_AREA);alpha=cv2.resize(np.uint8(dynamic==0)*255,(3072,1536),interpolation=cv2.INTER_NEAREST);alpha[int(.94*len(alpha)):]=0
    save_limited(Image.fromarray(np.dstack([small,alpha])),a.out/(base+'-photo.webp'),quality=89)
    # Fallback preserves scene appearance only, not geometry. Remove moving
    # objects, camera nadir, close structures and fence pixels before warping.
    bw,bh=2048,1024;back=cv2.resize(rgb,(bw,bh),interpolation=cv2.INTER_AREA);blab=cv2.resize(lab,(bw,bh),interpolation=cv2.INTER_NEAREST);bwld=rays(bw,bh)@R.T
    bd=cv2.resize(dep,(bw,bh),interpolation=cv2.INTER_NEAREST);bv=cv2.resize(valid.astype(np.uint8),(bw,bh),interpolation=cv2.INTER_NEAREST)>0
    clean=(cv2.resize(dynamic,(bw,bh),interpolation=cv2.INTER_NEAREST)==0)&(blab!=255)&~np.isin(blab,[0,1,3,4,5,6,7,11,12,13,14,15,16,17,18])
    clean&=((~bv)|(bd>20)|(blab==10));clean&=(bwld[...,1]>-.14)|(bwld[...,0]>.25);clean[int(.94*bh):]=False
    proxy=np.where(bwld[...,0]>.25,900.,np.where(bv,np.clip(bd,24,450),75.)).astype(np.float32)
    water=(bwld[...,0]>.25)&(bwld[...,1]<-.025);proxy=np.where(water,np.clip((-5.6-C[1])/np.minimum(bwld[...,1],-.001),16,900),proxy);proxy=np.where(blab==10,1600.,proxy)
    views.append({'id':id,'pose':p,'assetBase':'mapillaryRoute/'+base,'measuredDepthPixels':int(valid.sum()),'fineSupportedPixels':int(vf.sum()),'rgb':back,'clean':clean,'proxy':proxy,'world':bwld,'C':C,'R':R})
    print('packed',id,int(valid.sum()),flush=True)
 for i,v in enumerate(views):
    result=v['rgb'].copy();valid=v['clean'].copy();initial=valid.copy();P=v['C']+v['world']*v['proxy'][...,None]
    order=sorted([j for j in range(len(views)) if i!=j],key=lambda j:np.linalg.norm(views[j]['C']-v['C']))
    for j in order[:4]:
        o=views[j];u,w=project((P-o['C'])@o['R'],o['rgb'].shape[1],o['rgb'].shape[0]);m=remap(o['clean'].astype(np.uint8),u,w,cv2.INTER_NEAREST)>0;sel=m&~valid
        if sel.any():result[sel]=remap(o['rgb'],u,w)[sel];valid|=sel
    dist,ix=distance_transform_edt(~valid,return_indices=True);nearest=result[tuple(ix)];blur=cv2.GaussianBlur(nearest,(0,0),10);result[~valid]=blur[~valid];result[(~valid)&(dist<4)]=nearest[(~valid)&(dist<4)]
    v['fallbackDirectPixels']=int(initial.sum());v['fallbackNeighborPixels']=int((valid&~initial).sum());v['fallbackInferredPixels']=int((~valid).sum())
    save_limited(Image.fromarray(result),a.out/('north-'+v['id']+'-fallback.webp'),quality=86)
 # robust line estimated from static fence/pole features, not surveyed.
 P=np.concatenate(railP);S=np.concatenate(railV)
 # Keep a local cluster around the previous estimated physical rail.
 expected=11.8+(P[:,2]+63.9)*.045;good=abs(P[:,0]-expected)<1.65;P=P[good];S=S[good]
 if len(P)>100 and len(np.unique(S))>=4:
    fit=least_squares(lambda ab:P[:,0]-(ab[0]+ab[1]*(P[:,2]+64)),[11.8,.045],loss='soft_l1',f_scale=.20,bounds=([9.,-.03],[15.,.12])).x
    rail={'xAtZMinus64':float(fit[0]),'dxDz':float(fit[1]),'sampleCount':len(P),'sourceViews':len(np.unique(S)),'medianResidualM':float(np.median(abs(P[:,0]-(fit[0]+fit[1]*(P[:,2]+64))))),'limits':'Static fence/pole label samples near the extrapolated rail; line is approximate, not a surveyed fence.'}
 else:rail={'xAtZMinus64':11.8,'dxDz':.045,'sampleCount':len(P),'sourceViews':len(np.unique(S)),'limits':'Insufficient measured support; previous approximate edge extrapolated.'}
 rows=[]
 for p in poses:
    if p['id'] in oldBy:
        i,q=oldBy[p['id']];rows.append({'id':p['id'],'pose':p,'assetBase':'mapillaryPilot/view-'+str(i),'fallbackSuffix':'-coherent.webp','block':'prior','measuredDepthPixels':q['observedDepthPixels']})
    else:
        v=next(q for q in views if q['id']==p['id']);rows.append({k:v[k] for k in ['id','pose','assetBase','measuredDepthPixels','fineSupportedPixels','fallbackDirectPixels','fallbackNeighborPixels','fallbackInferredPixels']}|{'fallbackSuffix':'-fallback.webp','block':'north'})
 route=[q['pose']['cameraLocalM'] for q in rows];length=float(route[0][2]-route[-1][2]);gaps=np.linalg.norm(np.diff(np.array(route)[:,[0,2]],axis=0),axis=1)
 report={'source':'andreymaznyak / Mapillary CC BY-SA 4.0, modified image/depth assets','views':rows,'ground':gr,'rail':rail,'walkLengthM':length,'maximumTrainingCameraGapM':float(gaps.max()),'newTrainingViews':len(new),'totalTrainingViews':len(rows),'wholeHoldoutIds':[q['id'] for q in json.load(open(a.combined/'poses.json'))['poses'] if q['role']=='holdout'],'limits':'Only direct cross-supported new stereo depth, textured static triangles, fitted shared ground, estimated rail and appearance-only fallback; no inferred depths in new block. Full lifelike or trained northern Gaussian model not claimed.'}
 a.report.write_text(json.dumps(report,indent=2)+'\n');print('route',length,'rail',rail,'new measured pixels',sum(v['measuredDepthPixels'] for v in views),flush=True)
if __name__=='__main__':main()
