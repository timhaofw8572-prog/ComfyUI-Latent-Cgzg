"""Optional PyTorch CPU mock test; run with the ComfyUI Python. Not a real H3 render."""
import torch
from types import SimpleNamespace
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "h3_samplingsupervision"))
from hybrid_phase import NativeHardPhase

class Layout:
    shapes={"video":(1,1,4,1,1),"audio":(1,1,2,4)}
    lengths={"video":2,"audio":2}
    def check(self,x):
        assert isinstance(x,torch.Tensor) and x.shape==(1,1,12)
    def head(self,x,name):
        self.check(x)
        if name=="video":
            return x[..., :4].view(self.shapes[name])[:,:, :2]
        return x[...,4:].view(self.shapes[name])[..., :2]

class Base:
    latent_shapes=list(Layout.shapes.values())
    def scale_latent_inpaint(self,**kw): pass
    def denoise_mask_conds(self,mask,shapes):
        assert shapes==self.latent_shapes
        return {"denoise_mask":"native_video","audio_denoise_mask":"native_audio"}

class Model:
    def __init__(self):
        self.inner_model=SimpleNamespace(inner_model=Base(),conds={"positive":[{"model_conds":{"minimax_payload":"reference"}}]})
        self.latent_image=torch.zeros(1,1,12)
        self.calls=0
        self.fail=False
    def __call__(self,x,sigma,**kwargs):
        assert self.inner_model.conds["positive"][0]["model_conds"]["denoise_mask"]=="native_video"
        assert self.inner_model.conds["positive"][0]["model_conds"]["minimax_payload"]=="reference"
        assert kwargs["denoise_mask"][0,0,0]==0
        assert self.latent_image[0,0,0]==7
        self.calls+=1
        if self.fail: raise RuntimeError("model failure")
        return x+1

def run():
    layout=Layout()
    p=SimpleNamespace(layout=layout,history={
        "video":torch.ones(1,1,2,1,1)*7,
        "audio":torch.ones(1,1,2,2)*8},
        weights={"video":None,"audio":torch.tensor([1.,.5]).reshape(1,1,1,2)})
    x=torch.zeros(1,1,12)
    m=Model(); oldconds=m.inner_model.conds;oldlatent=m.latent_image
    hard=NativeHardPhase(m,p,x,None)
    a=layout.head(hard.mask,"audio")
    assert torch.all(a[...,0]==0) and torch.all(a[...,1]==.5)
    result=hard.call(x,.4)
    assert m.calls==1 and m.inner_model.conds is oldconds and m.latent_image is oldlatent
    assert torch.all(layout.head(result,"video")==7)
    assert torch.all(layout.head(result,"audio")[...,0]==8)
    assert torch.all(layout.head(result,"audio")[...,1]==1)
    assert torch.all(result[...,2:4]==1)
    m.fail=True
    try: hard.call(x,.3)
    except RuntimeError: pass
    else: raise AssertionError("exception swallowed")
    assert m.inner_model.conds is oldconds and m.latent_image is oldlatent
    print("PASS native phase CPU mock: mask, hard cells, feather, conditioning, restoration")

if __name__=="__main__": run()
