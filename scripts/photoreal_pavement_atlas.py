"""Native-resolution, multi-view-agreeing ground atlas for the quality pilot.
Uses only training panoramas and fitted planar ground; no holdout pixels in fit.
Independent holdouts compare planar atlas with a supplied learned renderer.
"""
import argparse,io,json,zipfile,warnings,time
from pathlib import Path
import numpy as np,cv2
from PIL import Image
from scipy.spatial.transform import Rotation
def equirect(d,w,h):
    r=np.linalg.norm(d,axis=-1)
    return ((np.arctan2(d[...,0],-d[...,2])%(2*np.pi))*w/(2*np.pi)-.5).astype(np.float32),((.5-np.arcsin(np.clip(d[...,1]/np.maximum(r,1e-8),-1,1))/np.pi)*h-.5).astype(np.float32)
def camera(v):
    q=np.array(v['quatWXYZ']);return Rotation.from_quat(q[[1,2,3,0]]).as_matrix().astype(np.float32),np.array(v['cameraWorldM'],np.float32)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('dataset',type=Path);ap.add_argument('capture',type=Path);ap.add_argument('ground',type=Path);ap.add_argument('output',type=Path);ap.add_argument('--texel',type=float,default=.025);ap.add_argument('--eval-render',type=Path);ap.add_argument('--eval-size',type=int,default=768);a=ap.parse_args();cv2.setNumThreads(2);a.output.mkdir(parents=True,exist_ok=True)
    m=json.load(open(a.dataset/'manifest.json'));g=json.load(open(a.ground));plane=np.array(g.get('southPlaneYXZ',g['planeYXZ']));A,B,D=plane
    train=[v for v in m['views'] if v['role']=='train' and v['pitch']==-55];held=[v for v in m['views'] if v['role']=='holdout'];tids=sorted({v['photoId'] for v in train});hids={v['photoId'] for v in held};assert not set(tids)&hids
    O=np.array(m['worldOriginM']);C=np.array([v['cameraWorldM'] for v in train]);t=a.texel
    x0=np.floor((C[:,0].min()-14)/t)*t;z0=np.floor((C[:,2].min()-10)/t)*t
    nx=int(np.ceil((C[:,0].max()+14-x0)/t));nz=int(np.ceil((C[:,2].max()+10-z0)/t))
    xs=x0+(np.arange(nx,dtype=np.float32)+.5)*t;zs=z0+(np.arange(nz,dtype=np.float32)+.5)*t;W=np.zeros((nz,nx,4),np.float32);colors=np.zeros((nz,nx,4,3),np.uint8)
    f=m['size']/2/np.tan(np.radians(m['fovDegrees']/2));N=m['size']
    with zipfile.ZipFile(a.capture) as z:
        poses={p['id']:p for p in json.load(z.open('poses.json'))['poses']};assert all(poses[id]['role']=='train' for id in tids)
        for id in tids:
            q=poses[id];C=np.array(q['cameraLocalM'],np.float32);Q=np.array(q['rotationCameraToWorld'],np.float32)
            cols=np.flatnonzero(abs(xs-C[0])<19);rows=np.flatnonzero(abs(zs-C[2])<19)
            if not len(cols) or not len(rows):continue
            col=cols[0];r=rows[0];xx,zz=np.meshgrid(xs[cols],zs[rows]);P=np.stack([xx,A*xx+B*zz+D,zz],-1).astype(np.float32);v=P-C;dist=np.linalg.norm(v,axis=-1);inc=np.maximum(0,-v[...,1]/np.maximum(dist,1e-6))
            lab=np.array(Image.open(io.BytesIO(z.read('train/'+id+'-labels.png'))));u,w=equirect(v@Q,lab.shape[1],lab.shape[0]);ll=cv2.remap(lab,u,w,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
            sem=np.isin(ll,[0,1])&(dist<19)&(inc>.17)
            best=np.zeros(xx.shape,np.float32);bestcol=np.zeros((*xx.shape,3),np.uint8)
            for vi in [v for v in train if v['photoId']==id]:
                R,c=camera(vi);d=(P-c)@R.T;dep=d[...,2];u=f*d[...,0]/np.maximum(dep,1e-6)+N/2-.5;w=f*d[...,1]/np.maximum(dep,1e-6)+N/2-.5
                inside=sem&(dep>.2)&(u>=2)&(u<N-3)&(w>=2)&(w<N-3)
                mask=np.array(Image.open(a.dataset/'train/masks'/(vi['name']+'.png')).convert('L'))
                valid=cv2.remap(mask,u.astype(np.float32),w.astype(np.float32),cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)>0
                rgb=np.array(Image.open(a.dataset/'train/images'/vi['name']).convert('RGB'))
                co=cv2.remap(rgb,u.astype(np.float32),w.astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
                edge=np.minimum(np.minimum(u,N-1-u),np.minimum(w,N-1-w));score=np.where(inside&valid,inc**2/(dist**2+1)*np.clip(edge/(N*.15),0,1),0).astype(np.float32)
                choose=score>best;best[choose]=score[choose];bestcol[choose]=co[choose]
            wpatch=W[r:r+len(rows),col:col+len(cols)];cpatch=colors[r:r+len(rows),col:col+len(cols)];slot=np.argmin(wpatch,axis=-1);ri,ci=np.indices(best.shape);use=best>wpatch[ri,ci,slot];i,j=ri[use],ci[use];k=slot[use];wpatch[i,j,k]=best[use];cpatch[i,j,k]=bestcol[use]
            print(id,'observed candidate texels',int((best>0).sum()),flush=True)
        # Chunk medians keep peak RAM bounded and count agreement only across distinct camera sources.
        rgba=np.zeros((nz,nx,4),np.uint8);support=np.zeros((nz,nx),np.uint8)
        for start in range(0,nz,128):
            ww=W[start:start+128];cc=colors[start:start+128].astype(np.float32);valid=ww>0;cc[~valid]=np.nan
            with warnings.catch_warnings():
                warnings.simplefilter('ignore');med=np.nanmedian(cc,axis=2)
            agree=valid&(np.sum(np.nan_to_num(np.abs(cc-med[:,:,None,:]),nan=1e6),axis=-1)/3<19);n=agree.sum(-1);weights=ww*agree;tot=weights.sum(-1);val=np.nansum(cc*weights[...,None],axis=2)/np.maximum(tot[...,None],1e-8)
            rgba[start:start+128,:,:3]=np.uint8(np.clip(val+.5,0,255));rgba[start:start+128,:,3]=np.uint8(n>=2)*255;support[start:start+128]=n
        Image.fromarray(rgba).save(a.output/'ground-native.png');Image.fromarray(support).save(a.output/'support.png')
        if a.eval_render:
            until=time.monotonic()+180
            while not (a.eval_render/'metrics.json').exists() and time.monotonic()<until:time.sleep(2)
        results=[];side=a.eval_size;f2=side/2/np.tan(np.radians(m['fovDegrees']/2));xx,yy=np.meshgrid((np.arange(side,dtype=np.float32)+.5-side/2)/f2,(np.arange(side,dtype=np.float32)+.5-side/2)/f2);rays=np.stack([xx,yy,np.ones_like(xx)],-1)
        for vi in held:
            id=vi['photoId'];R,C=camera(vi);world=rays@R;den=world[...,1]-A*world[...,0]-B*world[...,2];lam=(A*C[0]+B*C[2]+D-C[1])/np.where(abs(den)>1e-8,den,1e-8);P=C+world*lam[...,None]
            u=((P[...,0]-x0)/t-.5).astype(np.float32);v=((P[...,2]-z0)/t-.5).astype(np.float32)
            col=cv2.remap(rgba,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
            q=poses[id];assert q['role']=='holdout';lab=np.array(Image.open(io.BytesIO(z.read('holdout/'+id+'-labels.png'))));u,v=equirect(world@np.array(q['rotationCameraToWorld']),lab.shape[1],lab.shape[0]);label=cv2.remap(lab,u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
            static=np.array(Image.open(a.dataset/'holdout/masks'/(vi['name']+'.png')).convert('L').resize((side,side),Image.Resampling.NEAREST))>0
            eligible=static&np.isin(label,[0,1])&(lam>0);valid=eligible&(col[...,3]>250)
            if valid.sum()<100:continue
            target=np.array(Image.open(a.dataset/'holdout/images'/vi['name']).convert('RGB').resize((side,side),Image.Resampling.LANCZOS),np.float32)/255
            pred=col[...,:3].astype(np.float32)/255;entry={'name':vi['name'],'groundEligible':int(eligible.sum()),'supported':int(valid.sum()),'atlasMAE':float(abs(pred-target)[valid].mean())}
            if a.eval_render:
                p=a.eval_render/(vi['name'][:-4]+'-render.jpg')
                if p.exists():
                    pred2=np.array(Image.open(p).convert('RGB').resize((side,side)),np.float32)/255
                    entry['gpuMAE']=float(abs(pred2-target)[valid].mean())
            results.append(entry)
            # Comparison only; transparent unsupported ground remains transparent.
            out=np.zeros((side,side,4),np.uint8);out[valid,:3]=col[valid,:3];out[valid,3]=255
            Image.fromarray(out).save(a.output/(vi['name'][:-4]+'-ground.png'))
    area=float((rgba[...,3]>0).sum()*t*t)
    rep={'source':m['source'],'planeYXZ':plane.tolist(),'boundsXZ':[float(x0),float(z0),float(x0+nx*t),float(z0+nz*t)],'dimensions':[nx,nz],'texelM':t,'trainPanoramas':len(tids),'holdoutPanoramas':len(hids),'observedAreaM2':area,'observedTexels':int((rgba[...,3]>0).sum()),'threePlusAreaM2':float((support>=3).sum()*t*t),'views':results,'limits':'Photograph-derived fitted plane, not new measured relief. Two distinct training panoramas must agree; unobserved areas transparent. Holdout pixels evaluation-only.'}
    (a.output/'manifest.json').write_text(json.dumps(rep,indent=2));print({k:v for k,v in rep.items() if k!='views'},flush=True)
if __name__=='__main__':main()
