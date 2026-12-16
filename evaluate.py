"""Portable inference/rescore using frozen Stage41 metric helpers."""
import argparse, csv, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from reproduction import stage41_2d_reference_evaluator as ev
import cv2
import numpy as np
import torch

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--low',type=Path,required=True); p.add_argument('--gt',type=Path,required=True)
    p.add_argument('--config',type=Path,required=True); p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True); p.add_argument('--device',default='cuda:0')
    p.add_argument('--limit',type=int,default=0,help='Smoke test only; zero evaluates all pairs')
    a=p.parse_args(); assert a.limit>=0
    def files(folder):
        return {x.name:x for x in folder.iterdir() if x.is_file() and x.suffix.lower()=='.png'}
    low,gt=files(a.low),files(a.gt)
    if not low or low.keys()!=gt.keys(): raise ValueError('PNG pairing mismatch')
    model,kind,_=ev.build_network_from_config(ROOT,a.config)
    state,key=ev.extract_state_dict(a.weights); model.load_state_dict(state,strict=True)
    model=model.to(a.device).eval(); print('MODEL',kind,'PARAMS',sum(x.numel() for x in model.parameters()),'STATE',key,flush=True)
    a.out.mkdir(parents=True,exist_ok=False); pred=a.out/'predictions';pred.mkdir()
    rows=[]
    with torch.inference_mode():
        for name in sorted(low)[:a.limit or None]:
            x,y=ev.read_rgb(low[name]),ev.read_rgb(gt[name]); assert x.shape==y.shape
            t=ev.tensor_from_rgb(x,torch.device(a.device)); z=ev.forward_with_window(model,t,4)
            if not torch.isfinite(z).all(): raise ValueError('Nonfinite prediction')
            z=ev.output_to_uint8_rgb(z,*x.shape[:2]); assert z.shape==y.shape
            if not cv2.imwrite(str(pred/name),cv2.cvtColor(z,cv2.COLOR_RGB2BGR)): raise IOError(name)
            rows.append(dict(image=name,psnr=ev.calculate_psnr(y,z),ssim=ev.calculate_ssim_rgb(y,z)))
            print(rows[-1],flush=True)
    with (a.out/'per_image.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    result=dict(images=len(rows),psnr=float(np.mean([r['psnr'] for r in rows])),ssim=float(np.mean([r['ssim'] for r in rows])),smoke_only=bool(a.limit))
    (a.out/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(result)
if __name__=='__main__': main()
