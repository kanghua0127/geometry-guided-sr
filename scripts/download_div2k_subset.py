"""Read official ZIPs with HTTP Range; retain exact compressed official pairs."""
import io,zipfile,urllib.request,argparse,json,time,zlib
from pathlib import Path
class RemoteZip(io.RawIOBase):
    def __init__(self,url):
        self.url=url;self.pos=0;self.cache_start=0;self.cache=b''
        with urllib.request.urlopen(urllib.request.Request(url,method='HEAD'),timeout=30) as r:self.size=int(r.headers['Content-Length'])
    def seekable(self):return True
    def tell(self):return self.pos
    def seek(self,off,whence=0):self.pos=off if whence==0 else self.pos+off if whence==1 else self.size+off;return self.pos
    def read(self,n=-1):
        n=min(n if n>=0 else self.size-self.pos,self.size-self.pos)
        if n<=0:return b''
        if self.cache_start<=self.pos and self.pos+n<=self.cache_start+len(self.cache):
            data=self.cache[self.pos-self.cache_start:self.pos-self.cache_start+n];self.pos+=n;return data
        fetch=min(max(n,1024*1024),self.size-self.pos)
        req=urllib.request.Request(self.url,headers={'Range':f'bytes={self.pos}-{self.pos+fetch-1}'})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req,timeout=90) as r:
                    if r.status!=206:raise RuntimeError('Server ignored range; refuse full archive')
                    data=r.read()
                assert len(data)==fetch;self.cache_start=self.pos;self.cache=data;self.pos+=n;return data[:n]
            except Exception:
                if attempt==2:raise
                time.sleep(2)
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='data/DIV2K');p.add_argument('--train-count',type=int,default=20);p.add_argument('--valid-count',type=int,default=6);p.add_argument('--splits',nargs='+',choices=['train','valid'],default=['train','valid']);p.add_argument('--kinds',nargs='+',choices=['HR','LR_bicubic_X4'],default=['HR','LR_bicubic_X4']);p.add_argument('--ids');p.add_argument('--manifest-out',default='reports/div2k_download_manifest.json');a=p.parse_args();out=Path(a.out);log=[]
    for split,count in [('train',a.train_count),('valid',a.valid_count)]:
        if split not in a.splits or count==0:continue
        for kind in a.kinds:
            url=f'https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_{split}_{kind}.zip'
            with zipfile.ZipFile(RemoteZip(url)) as z:
                files=sorted(x for x in z.namelist() if x.endswith('.png'))
                if a.ids:files=[x for x in files if Path(x).stem.removesuffix('x4') in a.ids.split(',')]
                else:files=files[:count]
                for name in files:
                    target=out/name
                    if target.exists() and zlib.crc32(target.read_bytes())==z.getinfo(name).CRC:continue
                    target.parent.mkdir(parents=True,exist_ok=True);data=z.read(name);target.write_bytes(data);print(name,len(data),flush=True)
                log.append(dict(url=url,out=str(out),files=files))
    Path(a.manifest_out).write_text(json.dumps(log,indent=2))
if __name__=='__main__':main()
