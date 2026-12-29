"""Retrieve official, free CC0 asset with pinned provider sizes and MD5s."""
from pathlib import Path
import json,subprocess,hashlib,concurrent.futures
R=Path('restore/tree-source');D=json.load(open('quality-pilot-387/polyhaven-jacaranda-source-manifest.json'))
def f(nv):
 n,v=nv;assert v['url'].startswith('https://dl.polyhaven.org/');p=R/n;p.parent.mkdir(parents=True,exist_ok=True)
 def verified():return p.is_file() and p.stat().st_size==v['size'] and hashlib.md5(p.read_bytes()).hexdigest()==v['md5']
 if not verified():subprocess.run(['curl','-fsSL','--retry','2','--max-time','180',v['url'],'-o',str(p)],check=True)
 assert verified(),n;print(n,'verified',flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=4)as e:list(e.map(f,D['files'].items()))
