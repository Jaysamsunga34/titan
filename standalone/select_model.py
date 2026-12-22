"""Validate and time deployment candidates without consulting test labels."""
from pathlib import Path
import json,subprocess,tempfile,time,random,statistics,struct,os
import numpy as np
import torch
try:
    from .export_cnn import export_cnn
except ImportError:
    from export_cnn import export_cnn
ROOT=Path(__file__).resolve().parent

@torch.inference_mode()
def select_model(net,calibration,validation,path,*,max_nrmse=.02,max_bytes=None,batch=1):
    if not 1<=batch<=len(validation) or len(calibration)==0:
        raise ValueError('supply calibration and validation batches')
    if calibration.untyped_storage().data_ptr()==validation.untyped_storage().data_ptr():
        raise ValueError('use separate calibration and validation allocations')
    ref=net(validation).flatten().numpy().astype(float)
    denom=max(np.linalg.norm(ref),1e-12)
    dest=Path(path)
    records=[]
    with tempfile.TemporaryDirectory(dir=dest.parent) as directory:
        d=Path(directory)
        validation.contiguous().numpy().tofile(d/'input')
        validation[:batch].contiguous().numpy().tofile(d/'batch')
        for name,factor in [('fp',None),('dynamic',None),('static90',.9),('static100',1.),('static110',1.1)]:
            model=d/name
            export_cnn(net,validation[:1],model,int8=name!='fp',calibration=calibration if factor else None,scale_factor=factor or 1.)
            row=dict(name=name,bytes=model.stat().st_size)
            records.append(row)
            if max_bytes is not None and row['bytes']>max_bytes:
                row['reject']='size';continue
            raw=subprocess.check_output([ROOT/'titan',model,d/'input'])
            output=np.frombuffer(raw,np.float32).astype(float)
            if output.shape!=ref.shape or not np.isfinite(output).all():
                row['reject']='invalid output';continue
            row['nrmse']=float(np.linalg.norm(ref-output)/denom)
            if row['nrmse']>max_nrmse:
                row['reject']='error';continue
            row['round_ns']=[]
        valid=[r for r in records if 'reject' not in r]
        if not valid:raise ValueError(f'No candidate passed: {records}')
        rng=random.Random(105)
        for _ in range(3):
            rng.shuffle(valid)
            for row in valid:
                p=subprocess.run([ROOT/'titan',d/row['name'],d/'batch','--bench'],capture_output=True,check=True)
                row['round_ns'].append(statistics.median(map(int,p.stderr.split())))
        for row in valid:row['ns']=statistics.median(row['round_ns'])
        fastest=min(r['ns'] for r in valid)
        # Within a 3% timing band prefer better numerical fidelity.
        win=min((r for r in valid if r['ns']<=1.03*fastest),key=lambda r:r['nrmse'])
        os.replace(d/win['name'],dest)
    return dict(winner=win['name'],batch=batch,max_nrmse=max_nrmse,max_bytes=max_bytes,candidates=records)
