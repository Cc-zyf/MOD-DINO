"""Check untouched tensor initialization and train/test config agreement on CPU."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys
ROOT=Path('/home/zyf/Desktop/compara_model/segdino/五折/模块替换消融/六替换沙盒')
PY='/home/zyf/anaconda3/envs/segdino310/bin/python'

def one(name):
    import torch
    torch.set_num_threads(2);torch.manual_seed(42)
    os.environ['MRF_MODE']='mrf';os.environ['MRF_DIL']='1,2,3'
    folder=ROOT/name if name!='formal' else Path('/home/zyf/Desktop/compara_model/segdino/五折/code/v1v2v3')
    sys.path.insert(0,str(folder));import engine as E
    common=['--data_dir','/home/zyf/Desktop/compara_model/segdino/五折/splits_folds/BUSI/BUSI_fold0',
        '--dataset','BUSI','--repo_dir','/home/zyf/Desktop/code/model_compare/segdino-main/dinov3',
        '--dino_ckpt','/home/zyf/Desktop/code/model_compare/segdino-main/web_pth/dinov3_vits16_pretrain.pth',
        '--input_h','64','--input_w','96','--candidate_strength','0.05']
    a=E.parser(True).parse_args(common+['--save_dir','unused'])
    b=E.parser(False).parse_args(common+['--ckpt','unused','--save_root','unused'])
    assert E.config(a)==E.config(b),'train/test config mismatch'
    m=E.build_model(a).cpu().eval()
    sig={k:hashlib.sha256(v.detach().contiguous().numpy().tobytes()).hexdigest() for k,v in m.state_dict().items()}
    (ROOT/('init_signature_'+name+'.json')).write_text(json.dumps(sig))
    if name!='formal':
        import tempfile
        # A temporary valid save/load checks actual strict loading and refusal of
        # a wrong variant, without writing any result/ training checkpoint.
        with tempfile.TemporaryDirectory(prefix='checkpoint_review_',dir=str(ROOT)) as d:
            p=Path(d)/'synthetic.pth';E.save_ckpt(p,m,a,1,.1,.1)
            E.load_checked(m,p,E.config(b),'cpu')
            wrong=E.config(b);wrong['variant']='deliberately_wrong_variant'
            try:E.load_checked(m,p,wrong,'cpu')
            except RuntimeError:pass
            else:raise AssertionError('wrong variant was accepted')
    print(name,'signature and strict-loading PASS',flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--one');a=ap.parse_args()
    if a.one:return one(a.one)
    names=['formal','R1_MRF_ASPP','R2_MRF_RFB','R4_ODTSA_ConvStem','R5_LGA_CBAM_V','R6_LGA_DWConv_V']
    for name in names:
        p=subprocess.run([PY,__file__,'--one',name],capture_output=True,text=True)
        if p.returncode:print(p.stdout,p.stderr);raise SystemExit(p.returncode)
        print(p.stdout[-400:],flush=True)
    base=json.loads((ROOT/'init_signature_formal.json').read_text())
    results=[]
    for name in names[1:]:
        v=json.loads((ROOT/('init_signature_'+name+'.json')).read_text())
        prefixes=('head.scratch.layer',) if name in ('R1_MRF_ASPP','R2_MRF_RFB') else (
            ('backbone.patch_embed.proj.',) if name=='R4_ODTSA_ConvStem' else
            ('deform_offset_conv.','deform_dw_conv.','deform_zero_proj.','replacement_cbam.'))
        differences=[k for k in base.keys() & v.keys() if not k.startswith(prefixes) and base[k]!=v[k]]
        item={'sandbox':name,'untouched_initialization_differences':differences,
              'train_test_config_equal':True,'strict_checkpoint_positive_and_negative':True}
        if name=='R6_LGA_DWConv_V':
            # Existing D2 is intentionally preserved; its old construction order
            # consumes a different RNG sequence before conditioner initialization.
            assert all(k.startswith('backbone.patch_embed.proj.conditioner.') for k in differences)
            item['reuse_limitation']='historical D2 changes RNG consumption before conditioner init; structurally identical untouched modules, not a bitwise paired initialization'
        else:assert not differences,(name,differences)
        results.append(item)
        print(name,'untouched tensor differences',len(differences),flush=True)
    (ROOT/'initialization_review.json').write_text(json.dumps(results,ensure_ascii=False,indent=2))
if __name__=='__main__':main()

