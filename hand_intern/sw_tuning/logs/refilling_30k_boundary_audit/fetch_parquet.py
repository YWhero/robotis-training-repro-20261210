from pathlib import Path
import json,subprocess,io,zipfile
P=Path(__file__).resolve().parent
class RemoteZip(io.RawIOBase):
 def __init__(self,url,size):self.url=url;self.size=size;self.pos=0;self.cache=[];self.fetch(max(0,size-262144),size)
 def fetch(self,start,end):
  b=subprocess.check_output(['curl','-fsSL','--retry','2','--max-time','45','--range',f'{start}-{end-1}',self.url],stderr=subprocess.DEVNULL)
  assert len(b)==end-start,(len(b),end-start);self.cache.append((start,b));return b
 def seekable(self):return True
 def readable(self):return True
 def tell(self):return self.pos
 def seek(self,off,whence=0):self.pos=off if whence==0 else self.pos+off if whence==1 else self.size+off;return self.pos
 def read(self,n=-1):
  end=self.size if n<0 else min(self.size,self.pos+n)
  if end<=self.pos:return b''
  for start,b in self.cache:
   if start<=self.pos and end<=start+len(b):out=b[self.pos-start:end-start];break
  else:out=self.fetch(self.pos,max(end,min(self.size,self.pos+1048576)))[:end-self.pos]
  self.pos=end;return out
for n in ['932','934']:
 mf=json.loads(Path(f'/tmp/refilling{n}_manifest_response').read_text());f=mf['files'][0];out=P/f'task{n}_meta';out.mkdir(exist_ok=True)
 with zipfile.ZipFile(RemoteZip(f['url'],f['size'])) as z:
  names=z.namelist();(out/'archive_inventory.json').write_text(json.dumps(names,indent=2));wanted=[name for name in names if name.endswith('meta/subtasks.parquet') or (name.startswith('data/') and name.endswith('.parquet'))]
  for name in wanted:
   b=z.read(name);dest=out/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(b)
  print(n,'metadata and episode Parquet extracted',len(wanted),flush=True)
 (out/'source.json').write_text(json.dumps({'dataset':mf['datasetId'],'archive_bytes':f['size'],'archive_sha256':f['sha256'],'method':'HTTP byte-range ZIP reads; only metadata extracted'},indent=2))
