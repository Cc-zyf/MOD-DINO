"""Fixed combination. Adaptive dense second module is always enabled."""
import os
COMBINATION='only2'
ENABLE_MRF=False
ENABLE_LGA=False
EXPECTED_MRF_MODE='plain'
def enforce_settings():
    mode=os.environ.get('MRF_MODE',EXPECTED_MRF_MODE)
    if mode!=EXPECTED_MRF_MODE:
        raise RuntimeError(f'{COMBINATION} requires MRF_MODE={EXPECTED_MRF_MODE}, got {mode}')
    os.environ['MRF_MODE']=EXPECTED_MRF_MODE
    if ENABLE_MRF and os.environ.get('MRF_DIL','1,2,3')!='1,2,3':
        raise RuntimeError('This sandbox requires MRF_DIL=1,2,3')
    os.environ.setdefault('MRF_DIL','1,2,3')
    return {'mrf':ENABLE_MRF,'adaptive_dense_tokens':True,'lga':ENABLE_LGA}
