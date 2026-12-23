"""Build explicit measured/static-inferred RGB-D layers from training views.
Monocular depth fills only the inferred layer. Dynamic source pixels are alpha
masked in both layers. A common measured-pavement atlas is rendered separately.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np,cv2,onnxruntime as ort
from scipy.optimize import least_squares
from scipy.ndimage import distance_transform_edt
from PIL import Image
from prepare_mapillary_pilot import rays,project
from dense_mapillary_pilot import remap
W,H=1024,512
def depth_estimate(rgb,anchor,weights,sess):
    # Relative inverse depth inferred from six overlapping rectified crops.
    g=rays(W,H);N=392;f=N/2/np.tan(np.radians(60));x,y=np.meshgrid((np.arange(N,dtype=np.float32)+.5-N/2)/f,-(np.arange(N,dtype=np.float32)+.5-N/2)/f)
    num=np.zeros((H,W),np.float32);den=np.zeros((H,W),np.float32);fits=[]
    for heading,pitch in [(i*np.pi/3,-.10) for i in range(6)]+[(0,-1.2),(0,1.2)]:
        front=np.array([np.cos(pitch)*np.sin(heading),np.sin(pitch),-np.cos(pitch)*np.cos(heading)],np.float32);right=np.array([np.cos(heading),0,np.sin(heading)],np.float32);up=np.cross(right,front)
        face=front+x[...,None]*right+y[...,None]*up;face/=np.linalg.norm(face,axis=-1,keepdims=True)
        px,py=project(face,rgb.shape[1],rgb.shape[0]);pic=remap(rgb,px,py)
        inp=((pic.astype(np.float32)/255-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)).transpose(2,0,1)[None]
        pred=sess.run(None,{sess.get_inputs()[0].name:inp})[0].squeeze();dot=face@front
        ax,ay=project(face,W,H);w=remap(weights,ax,ay,cv2.INTER_NEAREST);target=remap(anchor,ax,ay,cv2.INTER_NEAREST)/np.maximum(dot,.1)
        sel=(w>0)&(abs(x)<1.4)&(abs(y)<1.4)&np.isfinite(pred)
        v=pred[sel][::3];t=target[sel][::3];ww=w[sel][::3]
        if len(v)<35:continue
        init=np.polyfit(v,t,1);q=least_squares(lambda ab:(ab[0]*v+ab[1]-t)*np.sqrt(ww),[max(1e-7,init[0]),init[1]],bounds=([1e-8,-np.inf],[np.inf,np.inf]),loss='soft_l1',f_scale=.012,max_nfev=35).x
        d=g@front;mx=((g@right)/np.maximum(d,1e-5)*f+N/2-.5).astype(np.float32);my=(-(g@up)/np.maximum(d,1e-5)*f+N/2-.5).astype(np.float32)
        inside=(d>0)&(mx>=0)&(mx<N-1)&(my>=0)&(my<N-1);w2=np.where(inside,np.maximum(0,1-np.maximum(abs(mx-N/2),abs(my-N/2))/(N/2))**1.2,0).astype(np.float32)
        inv=np.clip((q[0]*remap(pred,mx,my)+q[1])*d,1/1800,1/.4);num+=w2*inv;den+=w2
        fits.append({'headingDeg':float(np.degrees(heading)),'pitchDeg':float(np.degrees(pitch)),'anchors':len(v),'medianInverseDepthResidual':float(np.median(abs(q[0]*v+q[1]-t)))})
    return np.divide(num,den,out=np.ones_like(num)/900,where=den>1e-8),fits
def encode(depth,measured,static,ground):
    d=np.clip(depth,.4,1800);q=np.rint(np.log(d/.4)/np.log(1800/.4)*65535).astype(np.uint16)
    flags=np.where(static,np.where(ground,96,np.where(measured,255,160)),0)
    return np.stack([q>>8,q&255,flags],axis=-1).astype(np.uint8)
def main():
    p=argparse.ArgumentParser();p.add_argument('prepared',type=Path);p.add_argument('coarse',type=Path);p.add_argument('ground',type=Path);p.add_argument('model',type=Path);p.add_argument('public',type=Path);p.add_argument('report',type=Path);p.add_argument('--fine',type=Path);a=p.parse_args();a.public.mkdir(exist_ok=True,parents=True)
    cv2.setNumThreads(2);opts=ort.SessionOptions();opts.intra_op_num_threads=6;sess=ort.InferenceSession(str(a.model),opts,providers=['CPUExecutionProvider'])
    poses=[q for q in json.load(open(a.prepared/'poses.json'))['poses'] if q['role']=='train'];assert len(poses)==10
    plane=json.load(open(a.ground/'ground.json'));pa,pb,pc=plane['planeYXZ'];bx,bz,ex,ez=plane['boundsXZ'];g=rays(W,H);atlas=np.array(Image.open(a.ground/'ground.webp').convert('RGBA'))
    rows=[]
    for i,p in enumerate(poses):
        id=p['id'];C=np.array(p['cameraLocalM'],np.float32);R=np.array(p['rotationCameraToWorld'],np.float32);world=g@R.T
        rgb=np.array(Image.open(a.prepared/(id+'-rgb.webp')).convert('RGB'));lab=cv2.imread(str(a.prepared/(id+'-labels.png')),cv2.IMREAD_GRAYSCALE)
        lab2=cv2.resize(lab,(W,H),interpolation=cv2.INTER_NEAREST);dynamic=cv2.dilate(np.uint8((lab>=11)&(lab<=18)),np.ones((9,9),np.uint8));dynamic2=cv2.resize(dynamic,(W,H),interpolation=cv2.INTER_NEAREST)>0
        static=(~dynamic2)&(lab2!=255);static[int(H*.94):]=False
        q=np.load(a.coarse/(id+'-dense.npz'));md=cv2.resize(q['depth'],(W,H),interpolation=cv2.INTER_NEAREST);valid=cv2.resize(q['valid'].astype(np.uint8),(W,H),interpolation=cv2.INTER_NEAREST)>0
        # Use fine stereo when it independently validated. Keep coarse available
        # as a separately identified, lower-resolution measurement elsewhere.
        finecount=0
        if a.fine and (a.fine/(id+'-fine.npz')).exists():
            f=np.load(a.fine/(id+'-fine.npz'));d2=cv2.resize(f['depth'],(W,H),interpolation=cv2.INTER_NEAREST);v2=cv2.resize(f['valid'].astype(np.uint8),(W,H),interpolation=cv2.INTER_NEAREST)>0
            finecount=int(v2.sum());md=np.where(v2,d2,md);valid|=v2
        valid&=static&(lab2!=10)
        den=world[...,1]-pa*world[...,0]-pb*world[...,2];dg=(pa*C[0]+pb*C[2]+pc-C[1])/np.where(abs(den)>1e-6,den,1e-6);P=C+world*dg[...,None]
        ax=((P[...,0]-bx)/(ex-bx)*atlas.shape[1]-.5).astype(np.float32);ay=((P[...,2]-bz)/(ez-bz)*atlas.shape[0]-.5).astype(np.float32)
        atlasCoverage=(ax>0)&(ax<atlas.shape[1]-1)&(ay>0)&(ay<atlas.shape[0]-1)&(remap(atlas[...,3],ax,ay)>200)
        ground=((lab2==0)|(lab2==1)|(lab2==9))&static&(world[...,1]<-.18)&(dg>1)&(dg<21)&atlasCoverage
        ground&=(~valid)|(abs(md-dg)<np.maximum(.3,.16*dg))
        # Remove measured points categorized as the common fitted ground.
        sky=(lab2==10)|(world[...,1]>.60)
        far=(world[...,0]>.5)&(world[...,1]>-.02)&(world[...,1]<.32)&~valid&~ground
        anchor=np.where(valid,1/np.maximum(md,.4),np.where(ground,1/np.maximum(dg,.4),np.where(sky|far,1/1100,0))).astype(np.float32)
        w=np.where(valid,5.,np.where(ground,2.,np.where(sky|far,.7,0))).astype(np.float32)
        inv,fits=depth_estimate(rgb,anchor,w,sess)
        # Use only a small same-label neighborhood regularization around observed
        # depth, never misrepresent regularized pixels as measured.
        dist,ix=distance_transform_edt(~valid,return_indices=True);near=md[tuple(ix)];sametype=lab2==lab2[tuple(ix)]
        mix=np.clip(1-dist/4,0,1)*sametype;inv=inv*(1-mix)+mix/np.maximum(near,.4)
        inv=np.where(valid,1/np.maximum(md,.4),inv);inv=np.where(ground,1/np.maximum(dg,.4),inv);inv=np.where(sky,1/1800,inv);inv=np.where(far,1/900,inv)
        depth=np.clip(1/np.maximum(inv,1/1800),.4,1800)
        enc=encode(depth,valid,static,ground);Image.fromarray(enc).save(a.public/f'view-{i}-depth.webp',lossless=True,method=4)
        # Alpha mask removes all predicted moving objects from the projected mesh.
        alpha=cv2.resize(np.uint8(dynamic==0)*255,(rgb.shape[1],rgb.shape[0]),interpolation=cv2.INTER_NEAREST)
        alpha[int(rgb.shape[0]*.94):]=0;rgba=np.dstack([rgb,alpha]);Image.fromarray(rgba).save(a.public/f'view-{i}-photo.webp',quality=89,method=4)
        # A lower-res appearance-only fill layer is used exclusively for empty
        # pixels in the final composite. Inpainting is not geometric evidence.
        back=cv2.resize(rgb,(1920,960),interpolation=cv2.INTER_AREA);m=cv2.resize(np.uint8(dynamic>0),(1920,960),interpolation=cv2.INTER_NEAREST)*255
        m[int(.94*len(m)):]=255;back=cv2.inpaint(back,m,5,cv2.INPAINT_TELEA)
        Image.fromarray(back).save(a.public/f'view-{i}-fallback.webp',quality=83,method=4)
        row={'id':id,'pose':p,'observedDepthPixels':int(valid.sum()),'fineDepthPixels':finecount,'staticInferredPixels':int((static&~valid&~ground).sum()),'sharedGroundPixels':int(ground.sum()),'dynamicOrInvalidPixels':int((~static).sum()),'inferredFits':fits};rows.append(row)
        print(i,id,{k:row[k] for k in ('observedDepthPixels','staticInferredPixels','sharedGroundPixels','dynamicOrInvalidPixels')},flush=True)
        a.report.write_text(json.dumps({'source':'andreymaznyak / Mapillary CC BY-SA 4.0, November 20 2026, modified RGB-D layers','model':'Depth Anything V2 Small ONNX','modelSha256':hashlib.sha256(a.model.read_bytes()).hexdigest(),'dimensions':[W,H],'depthFlags':'RG log distance .4–1800 m; B=255 observed stereo, 160 inferred static, 96 common ground, 0 excluded; separate explicitly inferred appearance fallback.','limits':'Three whole held-out images not used. Monocular and far/sky priors are inferred, not measured. Inpainted appearance fallback is not geometry. Segmentation may miss dynamic objects.','views':rows},indent=2)+'\n')
if __name__=='__main__':main()
