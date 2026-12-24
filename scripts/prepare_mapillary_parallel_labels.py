"""Precompute segmentation and reduced images from authorized source cache.
Each worker owns a separate image; atomic outputs allow resume."""
import argparse,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
def worker(args):
 id,cache,out,model=args;import cv2,numpy as np,onnxruntime as ort
 from PIL import Image
 from prepare_mapillary_pilot import segment
 rgb=out/(id+'-rgb.webp');lab=out/(id+'-labels.png')
 if rgb.exists() and lab.exists():return id,'cached'
 cv2.setNumThreads(1);o=ort.SessionOptions();o.intra_op_num_threads=1;sess=ort.InferenceSession(str(model),o,providers=['CPUExecutionProvider'])
 img=np.array(Image.open(cache/(id+'.jpg')).convert('RGB'));labels=segment(img,sess)
 t=out/(id+'-tmp.png');Image.fromarray(labels).save(t);t.replace(lab)
 t=out/(id+'-tmp.webp');Image.fromarray(cv2.resize(img,(3840,1920),interpolation=cv2.INTER_AREA)).save(t,quality=91,method=4);t.replace(rgb)
 return id,'done'
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for x in ['cache','catalog','model','out']:p.add_argument(x,type=Path)
 p.add_argument('--min-z',type=float,required=True);p.add_argument('--max-z',type=float,required=True);p.add_argument('--jobs',type=int,default=3);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
 ids=[q['id'] for q in json.load(open(a.catalog))['images'] if a.min_z<=q['xzM'][1]<=a.max_z]
 with ProcessPoolExecutor(max_workers=a.jobs) as ex:
  for r in ex.map(worker,[(id,a.cache,a.out,a.model) for id in ids]):print(*r,flush=True)
