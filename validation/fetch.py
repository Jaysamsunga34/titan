import subprocess,concurrent.futures,zipfile,os
from pathlib import Path
(Path(__file__).parent/'data').mkdir(exist_ok=True)
os.chdir(Path(__file__).parent/'data')
url='https://physionet-open.s3.amazonaws.com/ptb-xl/ptb-xl-1.0.3.zip'
def fetch(pair):
 a,b=pair
 buf=subprocess.check_output(['curl','--retry','3','-fsSL','-r',f'{a}-{b-1}',url])
 assert len(buf)==b-a
 with open('archive.zip','r+b') as f:
  f.seek(a);f.write(buf)
Path('archive.zip').touch()
fetch((1827034512,1839504686))
with concurrent.futures.ThreadPoolExecutor(5) as pool:
 list(pool.map(fetch,[(a,min(380750000,a+16000000)) for a in range(0,380750000,16000000)]))
with zipfile.ZipFile('archive.zip') as z:
 for n in z.namelist():
  if n.endswith(('/scp_statements.csv','/ptbxl_database.csv','/LICENSE.txt')):Path(n.split('/')[-1]).write_bytes(z.read(n))
 print('100 Hz records downloaded')
