"""Add a new measured-only south block to the established streamed route.
Reuse existing north assets/poses unchanged. No holdout photo or depth
is included. Photo fallback is an explicitly inferred appearance layer.
"""
import argparse,json
from pathlib import Path
import numpy as np,cv2
from PIL import Image
from scipy.ndimage import distance_transform_edt
from prepare_mapillary_pilot import rays,project
from dense_mapillary_pilot import remap
from pack_mapillary_route import save_limited
W,H=1024,512
def main():
 p=argparse.ArgumentParser();p.add_argument('prepared',type=Path);p.add_argument('fine',type=Path);p.add_argument('coarse',type=Path);p.add_argument('ground',type=Path);p.add_argument('previous',type=Path);p.add_argument('out',type=Path);p.add_argument('report',type=Path);p.add_argument('--new',type=int,default=14);p.add_argument('--train',type=int,default=18);p.add_argument('--held',type=int,default=4);p.add_argument('--total-train',type=int,default=37);p.add_argument('--total-held',type=int,default=9);p.add_argument('--prefix',default='mapillaryRouteSouth/');p.add_argument('--block',default='south');p.add_argument('--rail',type=Path);p.add_argument('--local-plane',type=Path,help='Explicit fitted plane for the newly packed block');a=p.parse_args();cv2.setNumThreads(2)
 a.out.mkdir(parents=True,exist_ok=True);old=json.load(open(a.previous));g=json.load(open(a.ground));pa,pb,pc=json.load(open(a.local_plane))['planeYXZ'] if a.local_plane else g['southPlaneYXZ']
 poses=json.load(open(a.prepared/'poses.json'))['poses'];train=[q for q in poses if q['role']=='train'];held=[q['id'] for q in poses if q['role']=='holdout'];oldIds={q['id'] for q in old['views']}
 new=[q for q in train if q['id'] not in oldIds];assert len(new)==a.new and len(train)==a.train and len(held)==a.held
 rows=[];views=[]
 for p0 in new:
    id=p0['id'];C=np.asarray(p0['cameraLocalM'],np.float32);R=np.asarray(p0['rotationCameraToWorld'],np.float32)
    f=np.load(a.fine/(id+'-fine.npz'));d=np.load(a.coarse/(id+'-dense.npz'))
    fine=cv2.resize(f['depth'],(W,H),interpolation=cv2.INTER_NEAREST);vf=cv2.resize(f['valid'].astype(np.uint8),(W,H),interpolation=cv2.INTER_NEAREST)>0
    coarse=cv2.resize(d['depth'],(W,H),interpolation=cv2.INTER_NEAREST);vc=cv2.resize(d['valid'].astype(np.uint8),(W,H),interpolation=cv2.INTER_NEAREST)>0
    dep=np.where(vf,fine,coarse);valid=vf|vc
    rgb=np.array(Image.open(a.prepared/(id+'-rgb.webp')).convert('RGB'));lab=np.array(Image.open(a.prepared/(id+'-labels.png')))
    dynamic=cv2.dilate(np.uint8((lab>=11)&(lab<=18)),np.ones((9,9),np.uint8));label=cv2.resize(lab,(W,H),interpolation=cv2.INTER_NEAREST);mask=cv2.resize(dynamic,(W,H),interpolation=cv2.INTER_NEAREST)==0
    mask[int(.94*H):]=False;valid&=mask&(label!=10)&(label!=255)
    world=rays(W,H)@R.T;P=C+world*dep[...,None]
    valid&=~(np.isin(label,[0,1,9])&(abs(P[...,1]-(pa*P[...,0]+pb*P[...,2]+pc))<.16))
    q=np.rint(np.log(np.clip(dep,.4,1800)/.4)/np.log(1800/.4)*65535).astype(np.uint16)
    encoded=np.stack([q>>8,q&255,valid.astype(np.uint8)*255],axis=-1).astype(np.uint8)
    base=a.block+'-'+id;save_limited(Image.fromarray(encoded),a.out/(base+'-depth.webp'),lossless=True)
    small=cv2.resize(rgb,(3072,1536),interpolation=cv2.INTER_AREA);alpha=cv2.resize(np.uint8(dynamic==0)*255,(3072,1536),interpolation=cv2.INTER_NEAREST);alpha[int(.94*len(alpha)):]=0
    save_limited(Image.fromarray(np.dstack([small,alpha])),a.out/(base+'-photo.webp'),quality=89)
    bw,bh=2048,1024;back=cv2.resize(rgb,(bw,bh),interpolation=cv2.INTER_AREA);blab=cv2.resize(lab,(bw,bh),interpolation=cv2.INTER_NEAREST);bwld=rays(bw,bh)@R.T
    bd=cv2.resize(dep,(bw,bh),interpolation=cv2.INTER_NEAREST);bv=cv2.resize(valid.astype(np.uint8),(bw,bh),interpolation=cv2.INTER_NEAREST)>0
    clean=(cv2.resize(dynamic,(bw,bh),interpolation=cv2.INTER_NEAREST)==0)&(blab!=255)&~np.isin(blab,[0,1,3,4,5,6,7,11,12,13,14,15,16,17,18])
    clean&=((~bv)|(bd>20)|(blab==10));clean&=(bwld[...,1]>-.14)|(bwld[...,0]>.25);clean[int(.94*bh):]=False
    proxy=np.where(bwld[...,0]>.25,900.,np.where(bv,np.clip(bd,24,450),75.)).astype(np.float32)
    water=(bwld[...,0]>.25)&(bwld[...,1]<-.025);proxy=np.where(water,np.clip((-5.6-C[1])/np.minimum(bwld[...,1],-.001),16,900),proxy);proxy=np.where(blab==10,1600.,proxy)
    row={'id':id,'pose':p0,'assetBase':a.prefix+base,'fallbackSuffix':'-fallback.webp','block':a.block,'measuredDepthPixels':int(valid.sum()),'fineSupportedPixels':int(vf.sum())}
    views.append({'row':row,'rgb':back,'clean':clean,'proxy':proxy,'world':bwld,'C':C,'R':R});print('packed',id,int(valid.sum()),flush=True)
 for i,v in enumerate(views):
    result=v['rgb'].copy();valid=v['clean'].copy();initial=valid.copy();P=v['C']+v['world']*v['proxy'][...,None]
    order=sorted([j for j in range(len(views)) if i!=j],key=lambda j:np.linalg.norm(views[j]['C']-v['C']))
    for j in order[:4]:
        o=views[j];u,w=project((P-o['C'])@o['R'],o['rgb'].shape[1],o['rgb'].shape[0]);m=remap(o['clean'].astype(np.uint8),u,w,cv2.INTER_NEAREST)>0;sel=m&~valid
        if sel.any():result[sel]=remap(o['rgb'],u,w)[sel];valid|=sel
    dist,ix=distance_transform_edt(~valid,return_indices=True);nearest=result[tuple(ix)];blur=cv2.GaussianBlur(nearest,(0,0),10);result[~valid]=blur[~valid];result[(~valid)&(dist<4)]=nearest[(~valid)&(dist<4)]
    row=v['row'];row.update({'fallbackDirectPixels':int(initial.sum()),'fallbackNeighborPixels':int((valid&~initial).sum()),'fallbackInferredPixels':int((~valid).sum())});rows.append(row)
    save_limited(Image.fromarray(result),a.out/(a.block+'-'+row['id']+'-fallback.webp'),quality=86)
 allrows=sorted(old['views']+rows,key=lambda q:-q['pose']['cameraLocalM'][2]);assert len(allrows)==a.total_train
 fullheld=sorted(set(old['wholeHoldoutIds'])|set(held));assert len(fullheld)==a.total_held and not set(fullheld)&{q['id'] for q in allrows}
 route=np.array([q['pose']['cameraLocalM'] for q in allrows]);length=float(route[0,2]-route[-1,2]);gaps=np.linalg.norm(np.diff(route[:,[0,2]],axis=0),axis=1)
 report={'source':old['source'],'views':allrows,'ground':g,'groundAssetPrefix':a.prefix,'rail':old['rail'],'railExtension':json.load(open(a.rail)) if a.rail else old.get('railExtension'),'railNorthExtension':old.get('railNorthExtension'),'walkLengthM':length,'maximumTrainingCameraGapM':float(gaps.max()),'newTrainingViews':len(rows),'totalTrainingViews':len(allrows),'wholeHoldoutIds':fullheld,'limits':'New south stereo is measured only; physical rail and height interpolation approximate. Appearance fallback is inferred, separate from observed mesh. Learned field coverage is declared separately by the renderer.'}
 a.report.write_text(json.dumps(report,indent=2)+'\n');print('route',length,'new measured pixels',sum(v['measuredDepthPixels'] for v in rows),flush=True)
if __name__=='__main__':main()
