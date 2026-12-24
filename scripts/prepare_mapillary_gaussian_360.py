"""Prepare a shared 360-degree static radiance model using measured stereo.
Source photo IDs, not crops, determine the split. No held-out colors or depth
are used for choosing seeds or fitting. Preserve the prior western model.
Different geometry scales reflect near railings vs distant city architecture.
"""
import argparse,json
from pathlib import Path
import numpy as np,cv2
from scipy.spatial import cKDTree
from PIL import Image
from prepare_mapillary_gaussian_pilot import crop,project,coverage

DIRS={'west':[-1,-.055,.04],'north':[0,-.055,-1],'east':[1,-.055,-.04],'south':[0,-.055,1]}
def seed_candidates(root,fine,train,plane,resume,max_new,route_mode=False,route_aware=False,ground=None):
    points=[]; colors=[]; sources=[]; agree=[]; regions=[]
    track=np.array(sorted([q["cameraLocalM"] for q in train],key=lambda q:q[2]))
    def center(z):return np.interp(z,track[:,2],track[:,0])
    for i,p in enumerate(train):
        d=np.load(fine/(p['id']+'-fine.npz'));v=d['world'];lab=d['lab'];x,y,z=np.moveaxis(v,-1,0);h=y-(plane[0]*x+plane[1]*z+plane[2])
        if route_aware and ground:
            floor=plane[0]*x+plane[1]*z+plane[2]
            bands=ground.get('planeBands',[])
            if not bands and 'southPlaneYXZ' in ground:bands=[{'planeYXZ':ground['southPlaneYXZ'],'blendZ':ground['blendZ']}]
            for band in bands:
                pa,pb,pc=band['planeYXZ'];lo,hi=band['blendZ'];w=np.clip((z-lo)/(hi-lo),0,1);w=w*w*(3-2*w)
                floor=(1-w)*floor+w*(pa*x+pb*z+pc)
            h=y-floor
        static=np.isin(lab,[2,3,4,5,6,7,8])&d['valid']&(h>.18)&(h<450)&(y>-9)
        # Reject the busy walk lane: transient people are not static geometry.
        # The shared physical ground preserves the lane instead.
        west=(x<-.75)&(x>-195)&(z>-280)&(z<185)&(h<110)
        rail=(x>=-.75)&(x<17)&(z>-130)&(z<45)&(h<12)&((x>10.8)|(h>2.8))
        if route_mode:
            # Northern railing follows an approximate observed slope. Keep
            # near fixtures beside the busy walk lane, not within it.
            rail=(x>=-.75)&(x<17)&(z>-135)&(z<45)&(h<13)&((x>11.8+(z+64)*.045-1.45)|(h>2.8))
        if route_aware:
            # Follow the actual meandering camera path. Prevent isolated
            # crowd fragments from becoming learned walk-lane geometry.
            cx=center(z)
            west=(x<cx-2.4)&(x>-195)&(z>track[0,2]-90)&(z<track[-1,2]+90)&(h<115)
            rail=(x>=cx-2.4)&(x<cx+13)&(z>track[0,2]-12)&(z<track[-1,2]+12)&(h<13)&((x>cx+2.4)|(h>2.8))
        far=(x>300)&(x<1750)&(abs(z)<480)&(y<450)&np.isin(lab,[2,4,7])&(d['agree']>=2)
        ok=static&(west|rail|far)
        if route_mode:ok&=~far
        rgb=np.array(Image.open(root/(p['id']+'-rgb.webp')).convert('RGB'));rgb=cv2.resize(rgb,(v.shape[1],v.shape[0]),interpolation=cv2.INTER_AREA)
        points.append(v[ok]);colors.append(rgb[ok]);sources.append(np.full(ok.sum(),i));agree.append(d['agree'][ok]);regions.append(np.where(rail[ok],1,np.where(far[ok],2,0)))
    P=np.concatenate(points).astype(np.float32);RGB=np.concatenate(colors).astype(np.float32)/255;S=np.concatenate(sources);A=np.concatenate(agree);R=np.concatenate(regions)
    distance=np.linalg.norm((P[:,[0,2]]-np.array([5.,-37.])),axis=1)
    if route_aware:distance=cKDTree(track[:,[0,2]]).query(P[:,[0,2]])[0]
    ps=[];cs=[];vs=[];ns=[];rs=[];voxels=[]
    # Stratify physical resolution, not angular position, to prevent far
    # skyline points from absorbing the foreground budget.
    for low,hi,voxel in [(0,22,.085),(22,65,.20),(65,170,.40),(170,300,.85),(300,2000,2.2)]:
        mask=(distance>=low)&(distance<hi);q=P[mask];rgb=RGB[mask];s=S[mask];ar=A[mask];rg=R[mask]
        if not len(q):continue
        _,ix=np.unique(np.floor(q/voxel).astype(np.int32),axis=0,return_inverse=True)
        n=np.bincount(ix);N=len(n);src=np.zeros(N,np.uint64);np.bitwise_or.at(src,ix,np.uint64(1)<<s.astype(np.uint64));nv=np.array([int(x).bit_count() for x in src])
        ag=np.bincount(ix,weights=(ar>=2),minlength=N);r=np.rint(np.bincount(ix,weights=rg,minlength=N)/n).astype(np.uint8)
        keep=(nv>=2)|(ag>=1)
        if route_mode:keep|=(n>=2) # direct stereo, not an inferred surface
        if low>=300:keep&=(ag>=1)&(r==2)
        m=np.stack([np.bincount(ix,weights=q[:,k],minlength=N)/n for k in range(3)],axis=1)
        c=np.stack([np.bincount(ix,weights=rgb[:,k],minlength=N)/n for k in range(3)],axis=1)
        ps.append(m[keep]);cs.append(c[keep]);vs.append(nv[keep]);ns.append(n[keep]);rs.append(r[keep]);voxels.append(np.full(keep.sum(),voxel))
    P0=np.concatenate(ps).astype(np.float32);C0=np.concatenate(cs).astype(np.float32);V=np.concatenate(vs);N=np.concatenate(ns);R0=np.concatenate(rs);grid=np.concatenate(voxels)
    old=np.load(resume);nearest=cKDTree(old['xyz']).query(P0,k=1)[0]
    dist,ix=cKDTree(P0).query(P0,k=9)
    # Filter isolated outliers; do not bridge huge unsupported gaps with giant ellipses.
    valid=(nearest>np.maximum(grid*.6,.065))&(dist[:,5]<grid*7)
    rng=np.random.default_rng(2026);choices=[];stats={}
    for region,name,budget in [(1,'nearRail',int(max_new*.32)),(2,'eastSkyline',int(max_new*.12)),(0,'westAndEnds',max_new)]:
        k=np.where(valid&(R0==region))[0];n=min(len(k),budget if region!=0 else max_new-sum(len(q) for q in choices))
        weights=(.8+np.sqrt(V[k]))*(.7+np.sqrt(np.minimum(N[k],8)))
        choice=rng.choice(k,n,replace=False,p=weights/weights.sum()) if n else np.empty(0,int);choices.append(choice)
        stats[name]={'eligible':len(k),'selected':int(n),'multiCapture':int((V[choice]>=2).sum())}
    sel=np.concatenate(choices);neighbors=P0[ix[sel]]-P0[sel,None];cov=np.einsum('nki,nkj->nij',neighbors,neighbors)/8;val,axes=np.linalg.eigh(cov);axes=axes[:,:,::-1].astype(np.float32).copy();axes[:,:,2]*=np.sign(np.linalg.det(axes))[:,None]
    local=np.clip(dist[sel,5]*.64,grid[sel]*.40,grid[sel]*1.8)
    scale=np.stack([local,np.clip(np.sqrt(np.maximum(val[:,1],1e-6))/np.sqrt(np.maximum(val[:,2],1e-6))*local,.45*local,local),np.clip(np.sqrt(np.maximum(val[:,0],1e-7))*.68,.12*local,.42*local)],axis=1).astype(np.float32)
    result={'xyz':P0[sel],'color':C0[sel],'axes':axes,'scale':scale,'sourceCount':V[sel],'region':R0[sel]}
    return result,{'actualInputSamples':len(P),'filteredVoxels':len(P0),'previousTrainedGaussians':len(old['xyz']),'additionalMeasuredSeeds':len(sel),'regions':stats}

def run(a):
    cv2.setNumThreads(2);ground=json.load(open(a.ground));plane=ground['planeYXZ'];poses=json.load(open(a.prepared/'poses.json'))['poses']
    train=[p for p in poses if p['role']=='train'];held=[p for p in poses if p['role']=='holdout'];assert len(train)==a.train_count and len(held)==a.holdout_count and len(train)<=64
    seeds,stats=seed_candidates(a.prepared,a.fine,train,plane,a.resume,a.max_new,a.route_mode,a.route_aware,ground)
    old=np.load(a.resume);P=np.concatenate([old['xyz'],seeds['xyz']])
    ds=a.out/'train';ev=a.out/'heldout';ds.mkdir(exist_ok=True,parents=True);ev.mkdir(exist_ok=True)
    np.savez_compressed(ds/'additional.npz',**seeds)
    rows=[];evalrows=[]
    for p in train+held:
        for sector,direction in DIRS.items():
            img,mask,world,C,M,f,q,sky=crop(p,a.prepared,a.size,direction);cover=coverage(P,C,M,f,a.size);m=(mask>0)&(cover>0)
            folder=ds if p['role']=='train' else ev;id=p['id']+'-'+sector
            Image.fromarray(img).save(folder/(id+'-color.png'));Image.fromarray(mask*255).save(folder/(id+'-static.png'));Image.fromarray(m.astype(np.uint8)*255).save(folder/(id+'-fit.png'));Image.fromarray(sky*255).save(folder/(id+'-sky.png'))
            row={'id':id,'photoId':p['id'],'sector':sector,'role':p['role'],'C':C.tolist(),'rotationWorldToCamera':M.tolist(),'focal':float(f),'size':a.size,'directionWorld':direction,'staticPixels':int(mask.sum()),'seedSupportedPixels':int(m.sum())}
            if p['role']=='train':
                dep0=np.load(a.fine/(p['id']+'-fine.npz'));u,v=project(q,dep0['depth'].shape[1],dep0['depth'].shape[0]);dep=cv2.remap(dep0['depth'],u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);valid=cv2.remap(np.uint8(dep0['valid']),u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)>0
                dep=dep*(world@M[2]);valid&=m&(dep>.3);np.savez_compressed(folder/(id+'-depth.npz'),depth=dep.astype(np.float32),valid=valid);row['supervisedDepthPixels']=int(valid.sum());rows.append(row)
            else:evalrows.append(row)
    report={'source':'andreymaznyak / Mapillary CC BY-SA 4.0, 20 November 2026','directionsWorld':DIRS,'resolution':a.size,'fovVerticalDeg':88,'seed':stats,'train':rows,'heldoutCameras':[{k:v for k,v in r.items() if k not in ('staticPixels','seedSupportedPixels')} for r in evalrows],'limits':'Four heading sectors in a shared model. Holdout separation at original panorama level. No ground/sky/water or transient crowds trained; far skyline limited to directly supported static stereo points.'}
    (ds/'manifest.json').write_text(json.dumps(report,indent=2)+'\n');(ev/'manifest.json').write_text(json.dumps({'views':evalrows,'source':report['source']},indent=2)+'\n')
    print(json.dumps(stats,indent=2));print({s:{'trainStatic':sum(r['staticPixels'] for r in rows if r['sector']==s),'trainSupport':sum(r['seedSupportedPixels'] for r in rows if r['sector']==s)} for s in DIRS})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('prepared',type=Path);p.add_argument('fine',type=Path);p.add_argument('ground',type=Path);p.add_argument('resume',type=Path);p.add_argument('out',type=Path);p.add_argument('--size',type=int,default=384);p.add_argument('--max-new',type=int,default=42000);p.add_argument('--train-count',type=int,default=10);p.add_argument('--holdout-count',type=int,default=3);p.add_argument('--route-mode',action='store_true');p.add_argument('--route-aware',action='store_true');run(p.parse_args())
