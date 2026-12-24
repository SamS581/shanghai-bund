"""Training-only regularized stone paving; retain actual bands, lighting and
mineral texture while removing moving shadows/photogrammetric tearing.
Grid geometry is estimated from each observed tile's line segments. No holdout
images used for fitting. Output is explicitly modeled completion, not a scan."""
import argparse,json,math
from pathlib import Path
import numpy as np,cv2
from PIL import Image
from scipy.ndimage import gaussian_filter1d,median_filter
from scipy.signal import find_peaks

def smooth(rgb,w,s):
    w=w.astype(np.float32)
    den=cv2.GaussianBlur(w,(0,0),s)
    return cv2.GaussianBlur(rgb*w[...,None],(0,0),s)/np.maximum(den[...,None],1e-4),den

def main():
    p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('out',type=Path);p.add_argument('--tiles',nargs='*');a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True);cv2.setNumThreads(2)
    meta=json.load(open(a.scene/'scene-manifest.json'));ground=meta['pavement'];path=np.array(meta['splat']['routePointsM']);path=path[path[:,2].argsort()];reports=[]
    for t in ground['tiles']:
        if a.tiles and t['tile'] not in a.tiles:continue
        arr=np.asarray(Image.open(a.scene/t['file']).convert('RGBA'))
        h,w=arr.shape[:2];x0,z0,x1,z1=t['boundsXZ'];s=t['texelM'];z=z0+(np.arange(h)+.5)*s;x=x0+(np.arange(w)+.5)*s;X,Z=np.meshgrid(x,z);cx=np.interp(z,path[:,2],path[:,0]);dx=X-cx[:,None]
        rgb=arr[:,:,:3].astype(np.float32)/255;obs=arr[:,:,3]>250;central=obs&(abs(dx)<4.0)
        g=cv2.cvtColor(arr[:,:,:3],cv2.COLOR_RGB2GRAY);valid=cv2.erode(central.astype(np.uint8),np.ones((9,9),np.uint8));edges=cv2.Canny(cv2.GaussianBlur(g,(0,0),1.2),15,35)*valid
        lines=cv2.HoughLinesP(edges,1,np.pi/180,30,minLineLength=30,maxLineGap=10)
        theta=0.
        if lines is not None:
            d=lines.reshape(-1,4)[:,2:]-lines.reshape(-1,4)[:,:2];le=np.linalg.norm(d,axis=1);ang=((np.arctan2(d[:,1],d[:,0])+np.pi/4)%(np.pi/2))-np.pi/4
            hist,bins=np.histogram(ang,np.deg2rad(np.arange(-45,46,2)),weights=le);best=(bins[hist.argmax()]+bins[hist.argmax()+1])/2;sel=abs(ang-best)<np.deg2rad(5)
            theta=float(np.average(ang[sel],weights=le[sel])) if sel.any() else float(best)
        # Coordinates rotated about the tile corner, not the camera path.
        U=np.cos(theta)*(X-x0)+np.sin(theta)*(Z-z0);V=-np.sin(theta)*(X-x0)+np.cos(theta)*(Z-z0)
        # Estimate the robust dark stone stripe profile across the main walk.
        # Large warm lamp illumination is kept as a separate smooth RGB field.
        low,den=smooth(rgb,obs,1.4/s);med=np.median(rgb[central],axis=0)
        low=np.where(den[...,None]>.04,low,med)
        lum=rgb.mean(2);base=low.mean(2);res=lum-base
        vmin=V.min();vi=np.floor((V-vmin)/s).astype(int);n=vi.max()+1;pro=np.zeros(n);counts=np.zeros(n)
        # Restrict to actual observed central walk, median residual by cross-section.
        for k in np.unique(vi[central]):
            vals=res[(vi==k)&central];counts[k]=len(vals)
            if len(vals)>=15:pro[k]=np.median(vals)
        ok=counts>=15;pro=np.interp(np.arange(n),np.flatnonzero(ok),pro[ok]);pro=median_filter(pro,size=7);pro=gaussian_filter1d(pro,2)
        # Broad dark bands are observed, with hard seams estimated from gradients.
        stripe=np.clip((np.interp(V.ravel(),vmin+np.arange(n)*s,pro).reshape(h,w)),-.19,.08)
        # Infer grout spacing from line edge phase coherence, limit to plausible large slabs.
        def fit_grid(axis):
            vals=axis[edges>0];best=(0.,.65,0.)
            if len(vals)<100:return best
            for pitch in np.arange(.42,1.05,.01):
                c=np.mean(np.exp(2j*np.pi*vals/pitch));strength=abs(c)
                if strength>best[0]:best=(float(strength),float(pitch),float(np.angle(c)*pitch/(2*np.pi)))
            return best
        su,pu,ou=fit_grid(U);sv,pv,ov=fit_grid(V)
        # If there is no reliable periodic signal, use an explicitly estimated 0.65m slab, no false measured claim.
        if su<.065:pu=.65;ou=0
        if sv<.065:pv=.65;ov=0
        dist=lambda q,p,o:abs((q-o+p/2)%p-p/2)
        grout=np.exp(-np.minimum(dist(U,pu,ou),dist(V,pv,ov))**2/(2*.011**2))
        # Lift low frequency of shadowed regions toward local central appearance while preserving lamp warmth.
        # Mild natural material color variations from observed residual, suppress hard ghost boundaries.
        high=rgb-cv2.GaussianBlur(rgb,(0,0),2.)
        good=obs&(abs(res)<.07)
        texture=np.clip(high,-.025,.025)*good[...,None]
        out=np.clip(low+stripe[...,None]*.72-grout[...,None]*.075+texture*.45,0,1)
        # Only on the walkway, retain side textures outside the reconstructed central band.
        blend=np.clip((6.0-abs(dx))/1.5,0,1)*.92
        out=rgb*(1-blend[...,None])+out*blend[...,None]
        # Preserve original observation mask; fallback mesh beneath remains untouched.
        img=np.dstack((np.rint(out*255).astype(np.uint8),arr[:,:,3]))
        Image.fromarray(img,'RGBA').save(a.out/t['file'],compress_level=3)
        r={'tile':t['tile'],'angleDeg':float(np.degrees(theta)),'uPeriodM':pu,'vPeriodM':pv,'uCoherence':su,'vCoherence':sv,'estimatedGrid':su<.065 or sv<.065,'observedPixels':int(central.sum()),'limits':'Robust atlas-derived lighting and bands plus estimated grout geometry; shadows and surface defects may be removed. Original support unchanged.'};reports.append(r);print(r,flush=True)
    (a.out/'report.json').write_text(json.dumps(reports,indent=2))
if __name__=='__main__':main()
