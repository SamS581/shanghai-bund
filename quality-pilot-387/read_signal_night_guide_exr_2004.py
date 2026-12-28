"""Decode actual Blender EXR passes to float32 arrays without third-party
network dependencies. Preserve scene linear radiance and noncolor guides."""
import bpy,numpy as np,sys,json
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';tag=sys.argv[-1];folder=R/f'northern-night-guide-{tag}-private';D={}
for key in ('radiance','depth','normal','albedo'):
 p=next(folder.glob(key+'-*.exr'));im=bpy.data.images.load(str(p),check_existing=False);w,h=im.size;a=np.empty(w*h*4,np.float32);im.pixels.foreach_get(a);a=a.reshape(h,w,4)[::-1,:,:3].copy();D[key]=a;print(key,a.shape,np.nanmin(a),np.nanmax(a),flush=True);bpy.data.images.remove(im)
np.savez_compressed(R/f'northern-night-guide-{tag}-private.npz',**D)
