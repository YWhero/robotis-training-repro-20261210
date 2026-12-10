"""Focused failure cases for checksum verification and checkpoint cleanup."""
import json,tempfile,types,unittest
from pathlib import Path
from unittest.mock import patch
import publish_v2 as publish
class Tests(unittest.TestCase):
 def test_hashes_must_match(self):
  f={'path':'checkpoint-30000/file','size':3,'sha256':'expected','git_blob_sha1':'git'}
  api=types.SimpleNamespace(model_info=lambda *a,**k:types.SimpleNamespace(private=False,sha='rev',siblings=[types.SimpleNamespace(rfilename=f['path'],size=3,lfs=types.SimpleNamespace(sha256='wrong'))]))
  with self.assertRaises(RuntimeError):publish.verify(api,publish.REPO,[f])
  api.model_info=lambda *a,**k:types.SimpleNamespace(private=False,sha='rev',siblings=[types.SimpleNamespace(rfilename=f['path'],size=3,lfs=types.SimpleNamespace(sha256='expected'))])
  self.assertEqual(publish.verify(api,publish.REPO,[f]),'rev')
 def test_keep_latest_best_and_unuploaded(self):
  with tempfile.TemporaryDirectory() as td:
   out=Path(td);(out/'uploads').mkdir()
   for n in (30000,60000,90000,120000):(out/f'checkpoint-{n}').mkdir()
   (out/'checkpoint_status.json').write_text(json.dumps({'latest':str(out/'checkpoint-120000'),'best':str(out/'checkpoint-30000')}))
   for n in (30000,60000,120000):
    (out/'uploads'/f'step_{n}.json').write_text(json.dumps({'repo':publish.REPO,'step':n,'public':True}))
   publish.prune(out)
   self.assertTrue((out/'checkpoint-30000').exists());self.assertFalse((out/'checkpoint-60000').exists());self.assertTrue((out/'checkpoint-90000').exists());self.assertTrue((out/'checkpoint-120000').exists())
 def test_retry_manifest_excludes_itself(self):
  with tempfile.TemporaryDirectory() as td:
   root=Path(td);(root/'model.safetensors').write_bytes(b'payload')
   def emit():
    entries=[f for f in publish.records(root,'checkpoint-30000') if Path(f['path']).name!='SHA256SUMS']
    content=''.join(f"{f['sha256']}  {Path(f['path']).name}\n" for f in entries)
    (root/'SHA256SUMS').write_text(content);return content
   self.assertEqual(emit(),emit())
   self.assertNotIn('SHA256SUMS',(root/'SHA256SUMS').read_text())
if __name__=='__main__':unittest.main()
