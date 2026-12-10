import torch
from attention import LanguageAttnSupervisor, mask_to_targets, last_valid_queries

def test_mask_geometry_and_query_padding():
    masks=[torch.tensor([[1.,0.],[0.,0.]])]
    targets=mask_to_targets(masks,torch.tensor([[1,4,4]]))
    assert torch.equal(targets,torch.tensor([[1.,0.,0.,0.]]))
    assert last_valid_queries(torch.tensor([[1,1,0],[0,1,1]])).tolist()==[1,2]

def test_kl_improves_with_mass_on_mask():
    s=object.__new__(LanguageAttnSupervisor)
    s.layers=[15]
    target=torch.tensor([[1.,0.,0.,0.]])
    s.received={15:[torch.tensor([.25,.25,.25,.25])]}
    bad=s.loss(target)
    s.received={15:[torch.tensor([.7,.1,.1,.1])]}
    assert s.loss(target)<bad
    s.received={15:[torch.tensor([1.,0.,0.,0.])]}
    assert s.loss(target)==0

if __name__=='__main__':
    test_mask_geometry_and_query_padding()
    test_kl_improves_with_mass_on_mask()
    print('2 attention geometry/KL checks passed')
