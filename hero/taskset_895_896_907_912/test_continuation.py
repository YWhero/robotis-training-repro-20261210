"""CPU-only regression of smooth LR boundaries and pinned Trainer state restore."""
import copy,json,math,tempfile,unittest
from pathlib import Path
import torch
from transformers import Trainer,TrainingArguments
from continuation_schedule import TailMultiplier,ContinuationScheduleMixin,END

class TinyTrainer(ContinuationScheduleMixin,Trainer):
    pass

class Tests(unittest.TestCase):
    def test_curve_boundaries_and_no_overshoot(self):
        f=TailMultiplier()
        self.assertEqual(f(150000),0)
        self.assertEqual(f(151000),.01)
        self.assertEqual(f(210000),0)
        values=[f(step) for step in range(150000,210001)]
        self.assertTrue(all(0<=value<=.01 for value in values))
        self.assertTrue(all(a<=b for a,b in zip(values[:1000],values[1:1001])))
        self.assertTrue(all(a>=b for a,b in zip(values[1000:],values[1001:])))
        self.assertLess(f(150001),3e-8)
        self.assertLess(abs(f(150999)-f(151000)),3e-8)
        self.assertLess(abs(f(151000)-f(151001)),3e-8)

    def restore_case(self,step,original):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);checkpoint=root/'checkpoint';checkpoint.mkdir()
            model=torch.nn.Linear(2,1)
            opt=torch.optim.AdamW([{'params':[model.weight],'lr':1e-5,'group_name':'vision'},
                                  {'params':[model.bias],'lr':1e-4,'group_name':'action'}])
            (model(torch.ones(1,2)).sum()).backward();opt.step();opt.zero_grad()
            for value in opt.state.values():value['step'].fill_(step)
            schedule=torch.optim.lr_scheduler.LambdaLR(opt,(lambda n:0.) if original else TailMultiplier())
            schedule.last_epoch=step;schedule._step_count=step+1
            lrs=[base*TailMultiplier()(step) for base in schedule.base_lrs]
            for group,lr in zip(opt.param_groups,lrs):group['lr']=lr
            schedule._last_lr=lrs
            saved=copy.deepcopy(opt.state_dict())
            torch.save(saved,checkpoint/'optimizer.pt');torch.save(schedule.state_dict(),checkpoint/'scheduler.pt')
            (checkpoint/'trainer_state.json').write_text(json.dumps({'global_step':step}))
            resumed=torch.nn.Linear(2,1)
            new_opt=torch.optim.AdamW([{'params':[resumed.weight],'lr':1e-5,'group_name':'vision'},
                                      {'params':[resumed.bias],'lr':1e-4,'group_name':'action'}])
            args=TrainingArguments(output_dir=str(root/'out'),max_steps=END,use_cpu=True,report_to='none',disable_tqdm=True)
            trainer=TinyTrainer(model=resumed,args=args,optimizers=(new_opt,None))
            trainer.create_scheduler(END);trainer._load_optimizer_and_scheduler(str(checkpoint))
            actual=trainer.optimizer.state_dict()
            for k,v in saved['state'].items():
                for field in ('step','exp_avg','exp_avg_sq'):self.assertTrue(torch.equal(v[field],actual['state'][k][field]))
            self.assertEqual([g['lr'] for g in trainer.optimizer.param_groups],lrs)
            (resumed(torch.ones(1,2)).sum()).backward();trainer.optimizer.step();trainer.lr_scheduler.step()
            self.assertEqual(trainer.lr_scheduler.last_epoch,step+1)
            for group,base in zip(trainer.optimizer.param_groups,trainer.lr_scheduler.base_lrs):
                self.assertAlmostEqual(group['lr'],base*TailMultiplier()(step+1),places=20)
            self.assertTrue((root/'out/continuation_resume_audit.json').exists())

    def test_original_zero_lr_boundary_restores_moments(self):self.restore_case(150000,True)
    def test_continuation_checkpoint_restores_next_lr(self):self.restore_case(180000,False)

if __name__=='__main__':unittest.main()
