"""Verified official Poly Haven CC0 Jacaranda botanical analogue, chosen for
broad dense mature canopy rather than the earlier sparse 4.6m tree.
Not the actual species or individually scanned Bund trees."""
import json,hashlib,subprocess,concurrent.futures
from pathlib import Path
p=Path('quality-pilot-387/assets/mature-tree-475');m=json.load(open(p/'api-files.json'))['blend']['1k']['blend'];fs=[('jacaranda_tree_1k.blend',m),*m['include'].items()]
def get(item):
 n,q=item;f=p/n;f.parent.mkdir(parents=True,exist_ok=True);subprocess.run(['curl','-fsSL','--retry','2','--max-time','180','-A','Mozilla/5.0',q['url'],'-o',str(f)],check=True);h=hashlib.file_digest(open(f,'rb'),'md5').hexdigest();assert h==q['md5'] and f.stat().st_size==q['size'];return {'file':n,'bytes':f.stat().st_size,'md5':h}
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:r=list(ex.map(get,fs))
rep={'asset':'Jacaranda Tree','officialPage':'https://polyhaven.com/a/jacaranda_tree','license':'CC0','authors':'Rico Cilliers; Rob Tuytel guidance','downloaded':r,'limits':'Botanical analog, not an assertion of Shanghai tree species or exact branch shape.'};(p/'acquisition-report.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
