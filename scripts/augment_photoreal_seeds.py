"""Add train-only seeds from validated shared pavement and long-baseline skyline.
Optional directional sky shell is appearance at an assumed far radius, not measured depth.
All globally frozen holdout photos remain excluded.
"""
import argparse,json,struct,zipfile,shutil,io
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from photoreal_ply import export_ply
def read_cloud(path):
    with open(path,'rb') as f:
        while f.readline().strip()!=b'end_header':pass
        a=np.fromfile(f,dtype=[('xyz','<f4',(3,)),('rgb','u1',(3,))])
    return a['xyz'].copy(),a['rgb'].copy()
def write_cloud(sparse,xyz,rgb):
    sparse.mkdir(parents=True,exist_ok=True);n=len(xyz)
    with (sparse/'points3D.bin').open('wb') as f:
        f.write(struct.pack('<Q',n))
        # Exactly COLMAP point record; no synthetic feature tracks.
        for i,(p,c) in enumerate(zip(xyz,rgb)):f.write(struct.pack('<QdddBBBdQ',i+1,*p,*c,0.,0))
    with (sparse/'points3D.ply').open('wb') as f:
        f.write(f'ply\nformat binary_little_endian 1.0\nelement vertex {n}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n'.encode())
        a=np.empty(n,dtype=[('xyz','<f4',(3,)),('rgb','u1',(3,))]);a['xyz']=xyz;a['rgb']=rgb;a.tofile(f)
def project(x,w,h):
    d=np.linalg.norm(x,axis=-1)
    return ((np.arctan2(x[...,0],-x[...,2])%(2*np.pi))*w/(2*np.pi)-.5),((.5-np.arcsin(np.clip(x[...,1]/np.maximum(d,1e-8),-1,1))/np.pi)*h-.5)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('pilot');ap.add_argument('capture_zip');ap.add_argument('skyline');ap.add_argument('repo');ap.add_argument('destination');ap.add_argument('--sky-shell',action='store_true');a=ap.parse_args()
    pilot=Path(a.pilot);repo=Path(a.repo);out=Path(a.destination);sky=Path(a.skyline);rng=np.random.default_rng(20261224)
    m=json.load(open(pilot/'manifest.json'));o=np.array(m['worldOriginM']);ids={v['photoId'] for v in m['views'] if v['role']=='train'};held={v['photoId'] for v in m['views'] if v['role']=='holdout'}
    assert not ids&held
    with zipfile.ZipFile(a.capture_zip) as z:
        net=json.load(z.open('poses.json'))['poses'];train=[p for p in net if p['id'] in ids];allheld={p['id'] for p in net if p['role']=='holdout'};assert held<=allheld and all(p['role']=='train' for p in train)
        C=np.array([p['cameraLocalM'] for p in train]);s0=np.load(sky/'train/initial.npz');old=np.load(sky/'resume.npz')
        sky_manifest=json.load(open(sky/'train/manifest.json'));assert not ({r['id'] for r in sky_manifest['train']}&allheld)
        assert allheld=={r['id'] for r in sky_manifest['heldoutCameras']}
        # Ground alpha denotes actually cross-observed texture, no completed display asset.
        route=json.load(open(repo/'data/reconstruction/mapillary-route-490.json'));g=route['ground'];im=np.array(Image.open(repo/'public/mapillaryRoute490/ground.webp').convert('RGBA'));assert im.shape[:2]==tuple(g['dimensions'][::-1])
        bx,bz,*_=g['boundsXZ'];step=g['texelM'];x=bx+np.arange(im.shape[1])*step;zz=bz+np.arange(im.shape[0])*step
        jr=np.where((zz>=C[:,2].min()-10)&(zz<=C[:,2].max()+10))[0];ic=np.where((x>=C[:,0].min()-15)&(x<=C[:,0].max()+15))[0]
        r,c=np.where(im[np.ix_(jr,ic)][:,:,3]>0);r,c=jr[r],ic[c];xx=x[c];zv=zz[r];qa=np.column_stack([xx,zv]);near=cKDTree(C[:,[0,2]]).query(qa,k=1)[0]<14
        r,c,xx,zv=[q[near] for q in [r,c,xx,zv]]
        if len(r)>90000:
            sel=rng.choice(len(r),90000,replace=False);r,c,xx,zv=[q[sel] for q in [r,c,xx,zv]]
        ay,bz0,k=g['planeYXZ'];yy=ay*xx+bz0*zv+k
        for band in g.get('planeBands',[{'planeYXZ':g['southPlaneYXZ'],'blendZ':g['blendZ']}]):
            a0,b0,c0=band['planeYXZ'];l,h=band['blendZ'];t=np.clip((zv-l)/(h-l),0,1);t=t*t*(3-2*t);yy=yy*(1-t)+(a0*xx+b0*zv+c0)*t
        ground=np.column_stack([xx,yy,zv])-o;ground_color=im[r,c,:3]
        # Long-baseline depth measurements and earlier train-only optimized centers.
        oldsel=rng.choice(len(old['xyz']),60000,replace=False)
        far=np.concatenate([s0['xyz'],old['xyz'][oldsel]])-o;far_rgb=np.concatenate([s0['color'],1/(1+np.exp(-np.clip(old['dc'][oldsel],-12,12)))])
        far_rgb=np.uint8(np.clip(far_rgb*255+.5,0,255));far_ok=np.linalg.norm(far,axis=1)>135;far,far_rgb=far[far_ok],far_rgb[far_ok]
        # Optional far directional sky seeds. Semantic sky must agree in >=4 training panoramas.
        shell=np.empty((0,3));shell_rgb=np.empty((0,3),np.uint8)
        if a.sky_shell:
            az,el=np.meshgrid(np.deg2rad(np.arange(0,360,1.25)),np.deg2rad(np.arange(1.25,89,1.25)))
            D=np.stack([np.cos(el)*np.sin(az),np.sin(el),-np.cos(el)*np.cos(az)],-1).reshape(-1,3);colors=[]
            for p in train:
                id=p['id'];rgb=np.array(Image.open(io.BytesIO(z.read('train/'+id+'-rgb.webp'))).convert('RGB'));lab=np.array(Image.open(io.BytesIO(z.read('train/'+id+'-labels.png'))))
                V=D@np.array(p['rotationCameraToWorld']);u,v=project(V,rgb.shape[1],rgb.shape[0]);i=np.rint(v).astype(int).clip(0,rgb.shape[0]-1);j=np.rint(u).astype(int)%rgb.shape[1]
                u,v=project(V,lab.shape[1],lab.shape[0]);il=np.rint(v).astype(int).clip(0,lab.shape[0]-1);jl=np.rint(u).astype(int)%lab.shape[1]
                cc=rgb[i,j].astype(float);cc[lab[il,jl]!=10]=np.nan;colors.append(cc)
            cc=np.stack(colors);valid=np.count_nonzero(np.isfinite(cc[:,:,0]),axis=0)>=4
            shell=D[valid]*3000;shell_rgb=np.uint8(np.nanmedian(cc[:,valid],axis=0).round())
        near_xyz,near_rgb=read_cloud(pilot/'train/sparse/0/points3D.ply')
        # Avoid duplicated ground seed positions within a small 2.5 cm radius.
        mask=cKDTree(near_xyz).query(ground,k=1,workers=4)[0]>.025;ground,ground_color=ground[mask],ground_color[mask]
        xyz=np.concatenate([near_xyz,ground,far,shell]);rgb=np.concatenate([near_rgb,ground_color,far_rgb,shell_rgb]).astype(np.uint8)
        assert np.isfinite(xyz).all() and len(ground)>10000 and len(far)>50000
        # Stage copies with native training mask convention and the original CPU convention.
        if out.exists():raise FileExistsError(out)
        shutil.copytree(pilot/'train',out/'train')
        write_cloud(out/'train/sparse/0',xyz,rgb)
        (out/'train/sparse/0/points3D.txt').unlink(missing_ok=True)
        report={'source':m['source'],'seedPoints':len(xyz),'nearMeasuredSeeds':len(near_xyz),'observedGroundSeeds':len(ground),'skylineSeeds':len(far),'skylineMeasuredNew':int(np.count_nonzero(far_ok[:len(s0['xyz'])])),'skylinePriorTrained':int(np.count_nonzero(far_ok[len(s0['xyz']):])),'skyShellAppearanceSeeds':len(shell),'assumedSkyDistanceM':3000 if a.sky_shell else None,'globalHoldoutsExcluded':len(allheld),'pilotHoldoutsExcluded':sorted(held),'limits':'Ground inferred plane with train-only multi-view supported color; skyline mixes new measured and earlier optimized train-only seeds; optional sky at assumed far radius, not measured geometry. No heldout RGB read.'}
        (out/'manifest.json').write_text(json.dumps({**m,'seedPoints':len(xyz)},indent=2))
        (out/'augmentation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
