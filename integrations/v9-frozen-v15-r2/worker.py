"""Same frozen worker/model; one explicit native-collision policy intervention."""
import importlib.util,sys
from pathlib import Path
LOCAL=Path(__file__).resolve().parent;ROOT=LOCAL.parents[1]
sys.path.insert(0,str(LOCAL.parent/'light-cutin-diagnostic'))
import worker_trace as trace
spec=importlib.util.spec_from_file_location('_cutin_native_collision_policy',LOCAL/'native_collision.py');policy=importlib.util.module_from_spec(spec);spec.loader.exec_module(policy)
from common import read,write

def serve(model,namespace):
 core=getattr(model,'module',model);protocol=trace.frozen_worker.worker;cleanup=policy.install(core,protocol,read,write);original_write=protocol.atomic_json
 def announce(path,data):
  if Path(path)==protocol.JOB/'ready.json':data=dict(data,native_collision_postprocessor_policy=policy.POLICY)
  return original_write(path,data)
 protocol.atomic_json=announce
 try:return trace.trace_serve(model,namespace)
 finally:protocol.atomic_json=original_write;cleanup()
if __name__=='__main__':
 trace.frozen_worker.serve=serve;trace.frozen_worker.install();trace.frozen_worker.worker.main()
