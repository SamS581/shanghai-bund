"""CPU DA3 Small inference on the licensed source photographs.
Use upstream source revision 3d835ec1a5802d64a8b8b15f817a1ab54809bfe4 on
PYTHONPATH and model config/weights revision e08cab65ca0ec38e7826075418411ab90cab4da3.
Requires CPU PyTorch, torchvision, safetensors, omegaconf, addict, einops,
OpenCV, Pillow, NumPy, ImageIO, and tqdm. No model weights are distributed here.
"""
import argparse,json,time
from pathlib import Path
import numpy as np,torch
from PIL import Image,ImageOps
from safetensors.torch import load_file
from omegaconf import OmegaConf
from depth_anything_3.cfg import create_object
from depth_anything_3.utils.io.input_processor import InputProcessor
parser=argparse.ArgumentParser();parser.add_argument('model_dir',type=Path);parser.add_argument('source_dir',type=Path);parser.add_argument('output',type=Path);parser.add_argument('--set',choices=['central','telegraph','walk'],default='central');args=parser.parse_args()
torch.set_num_threads(5);torch.manual_seed(0)
cfg=json.loads((args.model_dir/'config.json').read_text())['config']
net=create_object(OmegaConf.create(cfg)).eval()
state=load_file(str(args.model_dir/'model.safetensors'),device='cpu')
if all(k.startswith('model.') for k in state):state={k[6:]:v for k,v in state.items()}
missing,unexpected=net.load_state_dict(state,strict=False)
print('Missing weights',missing,'Unexpected weights',unexpected)
# Upstream revision has six unused ray-head output parameters that are absent
# from this Small checkpoint. The learned main-depth and camera-decoder
# weights must all match exactly; the ray-pose branch is not used.
if unexpected or any('head.scratch.output_conv2_aux' not in k for k in missing):raise RuntimeError('Unmatched required weights')
names=['bund2025.jpg','taiwan.jpg','daily-news.jpg','chartered.jpg','palace.jpg'] if args.set=='central' else [f'{i:03}.jpg' for i in [25,29,33,37,41,45,49,53,57]] if args.set=='walk' else [f'{i:02}.jpg' for i in range(1,5)]
paths=[str((args.source_dir/n).resolve()) for n in names];imgs=[ImageOps.exif_transpose(Image.open(p)).convert('RGB') for p in paths];boxes=[]
if args.set in ['central','walk']:
 padded=[]
 for a in imgs:
  orig=a.size;a.thumbnail((504,504),Image.Resampling.LANCZOS);w,h=a.size;x0,y0=(504-w)//2,(504-h)//2
  pix=np.pad(np.asarray(a),((y0,504-h-y0),(x0,504-w-x0),(0,0)),mode='edge')
  padded.append(Image.fromarray(pix));boxes.append([x0,y0,w,h,*orig])
 imgs=padded
batch,_,_=InputProcessor()(imgs,None,None,process_res=504 if args.set in ['central','walk'] else 392,process_res_method='upper_bound_resize')
t=time.time()
with torch.inference_mode():raw=net(batch[None].float(),ref_view_strategy='first',use_ray_pose=False)
print('Inference seconds:',time.time()-t,'tensor shapes:',{k:list(v.shape) for k,v in raw.items() if isinstance(v,torch.Tensor)})
arrays={k:v.cpu().numpy() for k,v in raw.items() if isinstance(v,torch.Tensor)}
colors=(batch.numpy().transpose(0,2,3,1)*np.array([.229,.224,.225])+np.array([.485,.456,.406]))*255
arrays['rgb']=np.uint8(np.clip(colors,0,255));arrays['boxes']=np.array(boxes);arrays['paths']=np.array(paths)
np.savez_compressed(args.output,**arrays)
