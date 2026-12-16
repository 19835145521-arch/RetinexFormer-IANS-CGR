"""Portable proposed training entry; not the historical gate controller."""
import argparse, hashlib, os, runpy, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))

def main():
    import yaml
    from reproduction.stage41_6_common import ALPHAS, ROUTES, make_forward
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True);p.add_argument('--route',choices=ALPHAS,required=True)
    p.add_argument('--run',action='store_true');a=p.parse_args()
    cfg=a.config.resolve(); opt=yaml.safe_load(cfg.read_text(encoding='utf-8-sig'))
    if opt['network_g']['type']!='RetinexFormer_IANS_v3_GI' or opt['train']['total_iter']!=45000: raise ValueError('Expected primary GI 45k config')
    if opt['path'].get('resume_state') or opt['path'].get('pretrain_network_g'): raise ValueError('Fresh training only')
    if (ROOT/'experiments'/cfg.stem).exists(): raise FileExistsError('Existing run; refuse auto-resume')
    arch=ROOT/'basicsr/models/archs/RetinexFormer_IANS_v3_GI_arch.py'
    if hashlib.sha256(arch.read_bytes()).hexdigest()!='e62837be1fa45c420b4163372866b7c606b8610a3c11920e4bab57a63e4c9b49': raise ValueError('GI hash mismatch')
    if a.route!='All_A100' and a.route not in cfg.name: raise ValueError('Route/config filename mismatch')
    if a.route=='All_A100' and 'RetinexFormer_LOLv2_real_IANS_v3_GI_seed' not in cfg.name: raise ValueError('Use verified Full GI YAML')
    from basicsr.models.archs.RetinexFormer_IANS_v3_GI_arch import GradientIsolatedReliabilityStructureAwareNoiseSuppression as cls
    orig=cls.forward; cls.forward=make_forward(a.route) if a.route!='All_A100' else orig
    print('ROUTES',dict(zip(ROUTES,ALPHAS[a.route])),'CONFIG',cfg,flush=True)
    if not a.run: print('DRY_RUN_ONLY');return
    os.chdir(ROOT);entry=ROOT/'basicsr/train.py';sys.argv=[str(entry),'--opt',str(cfg),'--launcher','none']
    try: runpy.run_path(str(entry),run_name='__main__')
    finally: cls.forward=orig
if __name__=='__main__': main()
