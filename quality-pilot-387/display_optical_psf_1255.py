"""Optional physically based display transform for rendered linear HDR PFM.

No source photography is required. A normalized two-lobe highlight PSF
conserves linear radiance (up to image-boundary rounding). Explicitly keep
this separate from geometry reconstruction or scene radiance. For daytime
use bypass until day-specific reference tests exist."""
import argparse
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
from PIL import Image
def read_pfm(f):
 with Path(f).open('rb') as u:
  assert u.readline().strip()==b'PF';w,h=map(int,u.readline().split());s=float(u.readline());a=np.frombuffer(u.read(),dtype='<f4' if s<0 else '>f4').reshape(h,w,3)
 return np.flipud(a.copy())
def apply_psf(a,mode):
 assert mode in ('day','dusk','night')
 if mode=='day':return a.copy()
 # Night uses the same provisional approximation only when explicitly
 # requested; independently validated against dusk photographs so far.
 scale=a.shape[1]/800;v=np.maximum(a-.80,0)
 n=gaussian_filter(v,(2.3*scale,2.3*scale,0))
 w=gaussian_filter(v,(8.5*scale,8.5*scale,0))
 return np.maximum(a+.14*(.55*n+.45*w-v),0)
def to_display(a):
 a=np.clip(a,0,1)
 return np.clip(np.where(a<=.0031308,12.92*a,1.055*a**(1/2.4)-.055),0,1)
def run(src,dst,mode):
 a=read_pfm(src);assert np.isfinite(a).all();b=apply_psf(a,mode);assert np.isfinite(b).all()
 err=float(abs(b.sum(dtype='f8')-a.sum(dtype='f8'))/max(abs(a.sum(dtype='f8')),1e-8));assert err<1e-5,err
 Image.fromarray(np.uint8(to_display(b)*255+.5)).save(dst);return err
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('input');p.add_argument('output');p.add_argument('--mode',choices=('day','dusk','night'),required=True);a=p.parse_args();print('relative linear-render energy change',run(a.input,a.output,a.mode))
