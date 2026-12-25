"""Actual Cycles auxiliary pass denoising for all selected image directories.
Uses official CPU OIDN, preserves linear pass values and standard display
transform. Does not alter, inpaint, or hallucinate source geometry/colors."""
import bpy,numpy as np,sys,subprocess,json
from pathlib import Path
scene=bpy.context.scene;scene.view_settings.view_transform='Standard';scene.view_settings.look='None';scene.view_settings.exposure=0.;scene.view_settings.gamma=1.;scene.render.image_settings.file_format='PNG'
root=Path(sys.argv[sys.argv.index('--')+1]);oidn=Path('/tmp/oidn-408/oidn-2.3.3.x86_64.linux/bin/oidnDenoise');rows=[]
def pfm(f,a):
 h,w=a.shape[:2]
 with open(f,'wb') as q:q.write(f'PF\n{w} {h}\n-1.0\n'.encode());q.write(np.ascontiguousarray(a,dtype='<f4').tobytes())
def read(f):
 with open(f,'rb') as q:
  assert q.readline().strip()==b'PF';w,h=map(int,q.readline().split());sc=float(q.readline());return np.frombuffer(q.read(),dtype='<f4' if sc<0 else '>f4').reshape(h,w,3)
def save_render(a,path):
 h,w=a.shape[:2];i=bpy.data.images.new('linear actual pass',w,h,alpha=True,float_buffer=True);i.colorspace_settings.name='Linear Rec.709';r=np.dstack([a,np.ones((h,w),dtype=np.float32)]).astype('f4');i.pixels.foreach_set(r.ravel());i.save_render(str(path),scene=scene);bpy.data.images.remove(i)
for folder in sorted(root.iterdir()):
 if not folder.is_dir() or not list(folder.glob('beauty-*.exr')):continue
 for key in ['beauty','normal','albedo']:
  f=next(folder.glob(key+'-*.exr'));i=bpy.data.images.load(str(f));w,h=i.size;v=np.empty(w*h*4,'f4');i.pixels.foreach_get(v);a=v.reshape(h,w,4)[...,:3];pfm(folder/(key+'.pfm'),a);bpy.data.images.remove(i)
 command=[str(oidn),'--hdr',str(folder/'beauty.pfm'),'--alb',str(folder/'albedo.pfm'),'--nrm',str(folder/'normal.pfm'),'-q','high','-d','cpu','--threads','4','-o',str(folder/'denoised.pfm')]
 subprocess.run(command,check=True,stdout=subprocess.DEVNULL)
 orig=read(folder/'beauty.pfm');den=read(folder/'denoised.pfm');assert orig.shape==den.shape and np.isfinite(den).all()
 save_render(orig,folder/'beauty-display.png');save_render(den,root/(folder.name+'-oidn.png'));rows.append({'case':folder.name,'size':list(den.shape[:2]),'linearDifferenceMean':float(np.mean(abs(orig-den)))})
 for n in ['beauty','normal','albedo','denoised']:(folder/(n+'.pfm')).unlink(missing_ok=True)
 print(rows[-1],flush=True)
(root/'denoise-report.json').write_text(json.dumps({'source':'Actual HDR beauty/normal/albedo, official OIDN CPU','cases':rows,'limits':'Render-noise removal only, not a change in scene reconstruction.'},indent=2))
