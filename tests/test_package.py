"""Run with Python: actual package import using small dependency stubs, no model required."""
import ast, importlib.util, re, sys, tempfile, types
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
def module(name,**kw):
    m=types.ModuleType(name);m.__dict__.update(kw);sys.modules[name]=m;return m

def run():
    for p in ROOT.rglob("*.py"):
        ast.parse(p.read_bytes())
    torch=module("torch",no_grad=lambda:lambda f:f)
    comfy=module("comfy")
    comfy.samplers=module("comfy.samplers",KSAMPLER=type("KSAMPLER",(),{}))
    module("comfy.model_sampling",CONST=type("CONST",(),{}))
    module("comfy.nested_tensor",NestedTensor=type("NestedTensor",(),{}))
    module("comfy.utils",common_upscale=lambda *a:None,reshape_mask=lambda *a:None)
    module("folder_paths",get_output_directory=lambda:"output")
    module("safetensors",safe_open=lambda *a,**k:None)
    module("safetensors.torch",save_file=lambda *a,**k:None)
    name="_cgzg_package_test"
    spec=importlib.util.spec_from_file_location(name,ROOT/"__init__.py",submodule_search_locations=[str(ROOT)])
    pkg=importlib.util.module_from_spec(spec);sys.modules[name]=pkg;spec.loader.exec_module(pkg)
    expected={
      "CgzgH3LatentSave":"H3-Latent-Save","CgzgH3LatentLoad":"H3-Latent-Load",
      "CgzgH3SamplingSupervision":"H3-Latent-Reference-Continued","CgzgH3LatentTailContinued":"H3-Latent-Tail-Continued",
      "CgzgLTX25LatentSave":"LTX2.5-Latent-Save","CgzgLTX25LatentLoad":"LTX2.5-Latent-Load",
      "CgzgLTX25LatentContinued":"LTX2.5-Latent-Continued"}
    assert pkg.NODE_DISPLAY_NAME_MAPPINGS==expected and set(pkg.NODE_CLASS_MAPPINGS)==set(expected)
    for node in pkg.NODE_CLASS_MAPPINGS.values():
        node.INPUT_TYPES()
    for id in ("CgzgH3LatentSave","CgzgLTX25LatentSave"):
        req=pkg.NODE_CLASS_MAPPINGS[id].INPUT_TYPES()["required"]
        assert req["save_index"][1]["default"]==0 and req["overwrite_existing"][1]["default"] is False
    sup=pkg.NODE_CLASS_MAPPINGS["CgzgH3SamplingSupervision"]
    req=sup.INPUT_TYPES()["required"]
    assert req["continuation_mode"][0]==["full_hard","full_supervision","custom"]
    assert req["supervision_steps"][1]["default"]==2
    assert "refresh_schedule" not in req
    assert pkg.NODE_CLASS_MAPPINGS["CgzgH3LatentTailContinued"].INPUT_TYPES()["required"]["source_region"][0]==["head","tail"]
    h=importlib.import_module(name+".h3_samplingsupervision.hybrid_phase")
    assert h.hard_start("custom",2,10)==2 and h.hard_start("custom",20,10)==10
    calls=[]
    supmod=importlib.import_module(name+".h3_samplingsupervision.h3_sampling_supervision")
    class P:
        def apply(self,x,sigma): calls.append(("supervision",x))
    class H:
        def __init__(self,*a):calls.append(("switch",None))
        def call(self,x,sigma,*a,**k):calls.append(("hard",x));return x
    supmod.NativeHardPhase=H
    proxy=supmod._ModelProxy(lambda x,sigma:x,P(),2,None)
    for i in range(10):assert proxy(i,.5)==i
    assert calls==[("supervision",0),("supervision",1),("switch",None)]+[("hard",i) for i in range(2,10)]
    nsave=importlib.import_module(name+".numbered_save")
    with tempfile.TemporaryDirectory() as d:
        path=Path(d);pattern=re.compile(r"H3_(\d{5,})\.safetensors$")
        def save(i=0,o=False,v=b"old"):
            return nsave.save_numbered(path,"H3",pattern,i,o,lambda t:Path(t).write_bytes(v))
        assert save()[1]==1 and save(7)[1]==7 and save()[1]==8
        try:save(7)
        except FileExistsError:pass
        else:raise AssertionError("unexpected overwrite")
        assert save(7,True,b"new")[1]==7
        assert (path/"H3_00007.safetensors").read_bytes()==b"new"
    print("PASS: actual package import with mocked dependencies, 7 registrations, widget contracts, routing, explicit index, syntax")

if __name__=="__main__":run()
