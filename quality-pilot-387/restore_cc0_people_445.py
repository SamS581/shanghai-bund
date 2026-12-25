"""Retrieve only six exact previously verified public CC0 asset files, or
verify the on-disk binaries. Stop rather than substitute changed files."""
import hashlib,subprocess,json
from pathlib import Path
p=Path('quality-pilot-387/people-445-mint')
for r in json.load(open(p/'manifest.json'))['models']:
 f=p/r['file']
 def valid():return f.exists() and f.stat().st_size==r['bytes'] and hashlib.file_digest(open(f,'rb'),'sha256').hexdigest()==r['sha256']
 if not valid():
  temp=f.with_suffix('.download');subprocess.run(['curl','-fsSL','--max-time','60',r['downloadURL'],'-o',str(temp)],check=True)
  assert temp.stat().st_size==r['bytes'] and hashlib.file_digest(open(temp,'rb'),'sha256').hexdigest()==r['sha256'];temp.replace(f)
 assert valid();print('verified public CC0 file',f.name)
