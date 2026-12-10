"""Focused checks for subtask conditioning, right-only inputs, and upload verification."""
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest

from common import HERO,DATA
import modality
from publish import verify_remote,sha256,git_blob
from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader


class ContractTests(unittest.TestCase):
    def test_recovery_keeps_old_split_and_normalization(self):
        current=json.loads((DATA/'receipt.json').read_text())
        if 'validation_primary_episodes' not in current:self.skipTest('Not a recovered dataset')
        old=HERO/'data/taskset_784_809/prepared_validated'
        previous=json.loads((old/'receipt.json').read_text())
        for split in ['train','validation']:
            count=previous['splits'][split]['episodes']
            self.assertEqual(current['splits'][split]['episode_map'][:count],previous['splits'][split]['episode_map'])
            new_eps=[json.loads(x) for x in (DATA/split/'meta/episodes.jsonl').read_text().splitlines()]
            old_eps=[json.loads(x) for x in (old/split/'meta/episodes.jsonl').read_text().splitlines()]
            self.assertEqual(new_eps[:count],old_eps)
            self.assertEqual((DATA/split/'meta/stats.json').read_bytes(),(old/'train/meta/stats.json').read_bytes())
        selected={r['source_episode'] for v in current['splits'].values() for r in v['episode_map'] if r['task']=='809'}
        self.assertEqual(selected,set(range(99))-{20})

    def test_changed_dataset_requires_validated_transition(self):
        from train import validate_resume_transition
        base=dict(effective_batch=32,micro_batch=4,action_chunk=24,action_fps=15,dataset_receipt_sha256='before')
        changed=base|{'dataset_receipt_sha256':'after'}
        with tempfile.TemporaryDirectory(dir=HERO/'tmp') as name:
            folder=Path(name);(folder/'trainer_state.json').write_text(json.dumps({'global_step':15000}))
            with self.assertRaises(ValueError):validate_resume_transition(base,changed,folder,None)
            transition=dict(old_dataset_receipt_sha256='before',new_dataset_receipt_sha256='after',new_dataset=str(DATA),
                checkpoint_step=15000,old_split_membership_preserved=True,
                frozen_normalization_sha256={n:sha256(DATA/'train/meta'/n) for n in ['stats.json','relative_stats.json']})
            p=folder/'transition.json';p.write_text(json.dumps(transition))
            self.assertEqual(validate_resume_transition(base,changed,folder,p)['checkpoint_step'],15000)
            transition['frozen_normalization_sha256']['stats.json']='wrong';p.write_text(json.dumps(transition))
            with self.assertRaises(AssertionError):validate_resume_transition(base,changed,folder,p)

    def test_disjoint_recordings(self):
        receipt=json.loads((DATA/'receipt.json').read_text())
        for field in ['numeric_sha256','videos_sha256']:
            train={r[field] for r in receipt['splits']['train']['episode_map']}
            val={r[field] for r in receipt['splits']['validation']['episode_map']}
            self.assertFalse(train & val)

    def test_all_subtask_language_spans(self):
        for split in ['train','validation']:
            loader=LeRobotEpisodeLoader(DATA/split,modality.CONFIG,video_backend='torchcodec')
            for episode in loader.episodes_metadata:
                language=loader.create_language_from_meta(episode,episode['length'],'sub_task')
                self.assertEqual({s['subtask_index'] for s in episode['sub_tasks']},{0,1,2})
                for i,text in enumerate(language):
                    self.assertIn(text,[s['text'] for s in episode['sub_tasks'] if s['start']-12<=i<s['end']])

    def test_state_action_camera_contract(self):
        self.assertEqual(modality.CONFIG['state'].modality_keys,['arm_right'])
        self.assertEqual(modality.CONFIG['action'].modality_keys,['arm_right'])
        self.assertEqual(modality.CONFIG['action'].delta_indices,list(range(24)))
        self.assertEqual(len(modality.CONFIG['video'].modality_keys),3)
        for split in ['train','validation']:
            meta=DATA/split/'meta'
            self.assertEqual(json.loads((meta/'info.json').read_text())['fps'],15)
            self.assertEqual(list(json.loads((meta/'modality.json').read_text())['state']),['arm_right'])

    def test_normalization_train_only(self):
        for name in ['stats.json','relative_stats.json']:
            self.assertEqual((DATA/'train/meta'/name).read_bytes(),(DATA/'validation/meta'/name).read_bytes())

    def test_remote_checksums_and_size_gate(self):
        with tempfile.TemporaryDirectory(dir=HERO/'tmp') as directory:
            p=Path(directory)/'test.json';p.write_text('hello')
            record={'path':'test.json','size':5,'sha256':sha256(p),'git_blob_sha1':git_blob(p)}
            sibling=SimpleNamespace(rfilename=p.name,size=5,lfs=None,blob_id=git_blob(p))
            info=SimpleNamespace(private=False,siblings=[sibling],sha='revision')
            api=SimpleNamespace(model_info=lambda *a,**k:info)
            self.assertEqual(verify_remote(api,'Dongkkka/test','main',[record]),'revision')
            sibling.lfs=SimpleNamespace(sha256=record['sha256'])
            self.assertEqual(verify_remote(api,'Dongkkka/test','main',[record]),'revision')
            sibling.lfs.sha256='wrong'
            with self.assertRaises(RuntimeError):verify_remote(api,'Dongkkka/test','main',[record])
            sibling.lfs=None;sibling.size=6
            with self.assertRaises(RuntimeError):verify_remote(api,'Dongkkka/test','main',[record])
            sibling.size=5;info.private=True
            with self.assertRaises(RuntimeError):verify_remote(api,'Dongkkka/test','main',[record])


if __name__=='__main__':unittest.main()
