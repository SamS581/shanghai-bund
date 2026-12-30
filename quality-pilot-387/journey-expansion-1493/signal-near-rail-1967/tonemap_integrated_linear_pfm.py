"""Color management only, never a 3D render. Raw/filtered exact same transform."""
import argparse,sys,json,hashlib
from pathlib import Path
import bpy,numpy as np
p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--output',required=True);p.add_argument('--audit',required=True);a=p.parse_args(sys.argv[sys.argv.index('--')+1:])
src=Path(a.input);dst=Path(a.output);meta=json.load(open(a.audit));cm=meta['colorManagement'];rs=meta['renderImageSettings']
with src.open('rb') as f:
 assert f.readline().strip()==b'PF'
 w,h=map(int,f.readline().split());scale=float(f.readline());assert scale<0
 arr=np.frombuffer(f.read(),dtype='<f4').reshape(h,w,3)*abs(scale)
assert np.isfinite(arr).all() and arr.min()>=-.01 and [w,h]==[meta['width'],meta['height']]
rgba=np.ones((h,w,4),dtype=np.float32);rgba[:,:,:3]=arr
im=bpy.data.images.new('actual linear RGB',width=w,height=h,alpha=False,float_buffer=True);im.colorspace_settings.name='Linear Rec.709';im.pixels.foreach_set(rgba.ravel())
scene=bpy.context.scene;scene.view_settings.view_transform=cm['viewTransform'];scene.view_settings.look=cm['look'];scene.view_settings.exposure=cm['exposure'];scene.view_settings.gamma=cm['gamma'];scene.display_settings.display_device=cm['display']
assert rs['format']=='PNG' and rs['depth']=='8';scene.render.image_settings.file_format=rs['format'];scene.render.image_settings.color_mode=rs['mode'];scene.render.image_settings.color_depth=rs['depth'];im.save_render(str(dst.resolve()),scene=scene)
dst.with_suffix('.json').write_text(json.dumps(dict(inputSHA256=hashlib.sha256(src.read_bytes()).hexdigest(),outputSHA256=hashlib.sha256(dst.read_bytes()).hexdigest(),colorManagement=cm,no3DRender=True),indent=2))
