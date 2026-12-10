import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from common import HERO,DATA
import modality
import resources
import queue_job
import publish

class JobTests(unittest.TestCase):
    def test_changed_input_payload_refuses_start(self):
        with tempfile.TemporaryDirectory(dir=HERO/'tmp') as folder:
            root=Path(folder);payload=root/'payload';payload.write_bytes(b'abc')
            manifest=root/'input_manifest.json';manifest.write_text(json.dumps([dict(path='payload',size=3,sha256=hashlib.sha256(b'abc').hexdigest())]))
            plan=dict(dataset=str(root),input_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())
            queue_job.verify_inputs(plan)
            payload.write_bytes(b'xyz')
            with self.assertRaises(RuntimeError):queue_job.verify_inputs(plan)
    def test_real_input_split_contract_and_language(self):
        from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
        receipt=json.loads((DATA/'receipt.json').read_text())
        self.assertEqual([receipt['splits'][s]['episodes'] for s in ('train','validation')],[539,60])
        for key in ('numeric_sha256','videos_sha256'):
            groups=[{r[key] for r in receipt['splits'][s]['episode_map']} for s in ('train','validation')]
            self.assertFalse(groups[0]&groups[1]);self.assertEqual(len(groups[0]|groups[1]),599)
        for split in ('train','validation'):
            loader=LeRobotEpisodeLoader(DATA/split,modality.CONFIG,video_backend='torchcodec')
            for i,ep in enumerate(loader.episodes_metadata):
                language=loader.create_language_from_meta(ep,ep['length'],'sub_task')
                self.assertTrue(all(language));self.assertIn(len(ep['sub_tasks']),(1,3))
                df=loader._load_parquet_data(i)
                self.assertEqual(np.stack(df['state.arm_right']).shape,(ep['length'],8))
                self.assertEqual(np.stack(df['action.arm_right']).shape,(ep['length'],8))
        for name in ('stats.json','relative_stats.json'):
            self.assertEqual((DATA/'train/meta'/name).read_bytes(),(DATA/'validation/meta'/name).read_bytes())
        self.assertEqual(modality.CONFIG['action'].delta_indices,list(range(24)))
        self.assertEqual(modality.CONFIG['video'].modality_keys,['cam_left_head','cam_left_wrist','cam_right_wrist'])

    def test_no_start_before_verified_predecessor_completion(self):
        with tempfile.TemporaryDirectory(dir=HERO/'tmp') as folder:
            root=Path(folder);cp=root/'checkpoint-100000';cp.mkdir();log=root/'log';log.write_text('train_runtime')
            plan=dict(predecessor_pid=123,predecessor_start_ticks='1',predecessor_output=str(root),predecessor_log=str(log))
            with patch.object(queue_job,'pid_identity',return_value=dict(start_ticks='1',state='S')):
                self.assertFalse(queue_job.predecessor_completed(plan)[0])
            with patch.object(queue_job,'pid_identity',return_value=None):
                self.assertFalse(queue_job.predecessor_completed(plan)[0])
                for name in ('optimizer.pt','scheduler.pt','rng_state.pth','config.json','processor_config.json','statistics.json','embodiment_id.json','weights.safetensors'):(cp/name).write_bytes(b'x')
                (cp/'trainer_state.json').write_text(json.dumps(dict(global_step=100000,max_steps=100000)))
                (cp/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{'x':'weights.safetensors'}}))
                self.assertTrue(queue_job.predecessor_completed(plan)[0])
                log.write_text('stopped')
                self.assertFalse(queue_job.predecessor_completed(plan)[0])

    def test_busy_gpu_and_memory_prevent_start(self):
        with patch.object(resources,'memory_state',return_value={'available_working':80*resources.GIB}),patch.object(resources,'gpu_state',return_value={'pids':[456],'free':80*resources.GIB}),patch('shutil.disk_usage',return_value=SimpleNamespace(free=80*resources.GIB)):
            self.assertFalse(resources.ready_resources('uuid')[0])
        with patch.object(resources,'memory_state',return_value={'available_working':50*resources.GIB}),patch.object(resources,'gpu_state',return_value={'pids':[],'free':80*resources.GIB}),patch('shutil.disk_usage',return_value=SimpleNamespace(free=80*resources.GIB)):
            self.assertFalse(resources.ready_resources('uuid')[0])

    def test_partial_checkpoint_not_resumable(self):
        with tempfile.TemporaryDirectory(dir=HERO/'tmp') as folder:
            p=Path(folder)/'checkpoint-1000';p.mkdir();(p/'optimizer.pt').write_bytes(b'x')
            self.assertEqual(queue_job.complete_checkpoints(Path(folder)),[])

    def publication_fixture(self,root):
        output=root/'run/training';cp=output/'checkpoint-50000';cp.mkdir(parents=True)
        names=['config.json','processor_config.json','statistics.json','embodiment_id.json','optimizer.pt','scheduler.pt','rng_state.pth','trainer_state.json','recipe.json','dataset_receipt.json','inference_contract.json','complete.json','weights.safetensors']
        for name in names:(cp/name).write_bytes(b'{}')
        (cp/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{'x':'weights.safetensors'}}))
        (output/'training_complete.json').write_text(json.dumps(dict(steps=50000,smoke=False,final=str(cp),best=str(cp))))
        old=output/'checkpoint-49000';old.mkdir();(old/'complete.json').write_text('{}')
        for n in ('recipe.json','inference_contract.json','validation_selector.json','validation_history.jsonl','wandb_run.json'):(output/n).write_text('{}')
        (output.parent/'source_files_sha256.json').write_text('{}');(output.parent/'publication_target.json').write_text(json.dumps({'repo':'Dongkkka/test'}))
        code=root/'code';(code/'holder_adaptation').mkdir(parents=True);(code/'holder_adaptation/extensions.py').write_text('# extension')
        (root/'groot_workspace').mkdir();(root/'groot_workspace/hero_env.sh').write_text('# env');(root/'site.sh').write_text('# site')
        data=root/'prepared';data.mkdir()
        for n in ('receipt.json','decode_validation.json','full_video_frame_inventory.json','input_manifest.json'):(data/n).write_text('{}')
        download=root/'downloads/taskset_762_824';download.mkdir(parents=True)
        for task in ('762','773','821','822','824'):
            raw=root/'data/taskset_762_824/raw'/task/'meta';raw.mkdir(parents=True);(raw/'info.json').write_text('{}')
            (download/f'{task}_dataset.zip').write_bytes(b'archive')
            (download/f'{task}_extraction_receipt.json').write_text(json.dumps({'archive_sha256':hashlib.sha256(b'archive').hexdigest()}))
        return output,code,data,download

    def test_upload_verification_gates_cleanup(self):
        for corrupt in (True,False):
            with self.subTest(corrupt=corrupt),tempfile.TemporaryDirectory(dir=HERO/'tmp') as name:
                root=Path(name);output,code,data,download=self.publication_fixture(root)
                class API:
                    stage=None
                    def model_info(self,*a,**kw):
                        siblings=[]
                        if self.stage:
                            for f in self.stage.rglob('*'):
                                if f.is_file():siblings.append(SimpleNamespace(rfilename=str(f.relative_to(self.stage)),size=f.stat().st_size,lfs=SimpleNamespace(sha256='wrong' if corrupt else hashlib.sha256(f.read_bytes()).hexdigest())))
                        return SimpleNamespace(private=False,sha='verified-revision',siblings=siblings)
                    def upload_folder(self,**kw):self.stage=Path(kw['folder_path'])
                api=API()
                with patch.object(publish,'HERO',root),patch.object(publish,'CODE',code),patch.object(publish,'DATA',data),patch.object(publish,'credentials',return_value=('test-only',None)),patch('huggingface_hub.HfApi',return_value=api),patch('sys.argv',['publish','--output',str(output),'--repo','Dongkkka/test']):
                    if corrupt:
                        with self.assertRaises(RuntimeError):publish.main()
                        self.assertTrue((download/'762_dataset.zip').exists());self.assertFalse((output/'cleanup_complete.json').exists())
                        self.assertTrue((output/'checkpoint-49000').exists())
                    else:
                        publish.main();self.assertFalse((download/'762_dataset.zip').exists())
                        self.assertTrue((output/'checkpoint-50000/optimizer.pt').exists());self.assertTrue((output/'upload_verified.json').exists())
                        self.assertFalse((output/'checkpoint-49000').exists())
                        self.assertFalse((output/'public_package').exists())

if __name__=='__main__':unittest.main()
