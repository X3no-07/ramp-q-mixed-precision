"""Shared simulated W8A8 convolution and rank loss for the three QAT arms."""
import torch
from torch import nn
from torch.nn import functional as F

def fake_symmetric(x,scale):
    scaled=x/scale
    rounded=scaled.detach().round().clamp(-127,127)*scale
    clipped=scaled.clamp(-127,127)*scale
    # Exact dequantized forward value. Straight-through gradient only in representable range.
    return rounded+(clipped-clipped.detach())

class TrainingConv(nn.Module):
    def __init__(self,original,activation_scale):
        super().__init__()
        self.original=original
        self.register_buffer('activation_scale',activation_scale.detach().clone())
        w=original.weight.detach()
        self.register_buffer('weight_scale',w.abs().amax(dim=(1,2,3),keepdim=True).clamp_min(1e-12)/127)

    def forward(self,x):
        m=self.original
        return F.conv2d(fake_symmetric(x,self.activation_scale),fake_symmetric(m.weight,self.weight_scale),
                        m.bias,m.stride,m.padding,m.dilation,m.groups)

def ranking_loss(logits,pairs,margin=.25):
    """Logits [B,C,A]; pairs [batch, positive anchor, positive class, negative anchor, negative class]."""
    if logits.ndim != 3 or pairs.ndim != 2 or pairs.shape[1] != 5:
        raise ValueError((logits.shape,pairs.shape))
    if not pairs.numel():
        return logits.sum()*0
    b,p,c,n,d=pairs.T.long()
    return F.softplus(logits[b,d,n]-logits[b,c,p]+margin).mean()

def smoke():
    torch.set_num_threads(2)
    torch.manual_seed(4)
    conv=nn.Conv2d(3,8,3,padding=1)
    x=torch.randn(2,3,20,20,requires_grad=True)
    s=torch.tensor(.025)
    qat=TrainingConv(conv,s)
    reference=F.conv2d((x.detach()/s).round().clamp(-127,127)*s,
                       (conv.weight.detach()/qat.weight_scale).round().clamp(-127,127)*qat.weight_scale,
                       conv.bias.detach(),padding=1)
    pred=qat(x)
    torch.testing.assert_close(pred.detach(),reference,rtol=0,atol=0)
    m=ranking_loss(pred.flatten(2),torch.tensor([[0,3,2,33,5],[1,27,0,5,4]]))
    before=conv.weight.detach().clone()
    opt=torch.optim.SGD(qat.parameters(),lr=.03)
    opt.zero_grad()
    m.backward()
    assert torch.isfinite(conv.weight.grad).all() and conv.weight.grad.norm()>0
    assert torch.isfinite(x.grad).all() and x.grad.norm()>0
    opt.step()
    assert not torch.equal(before,conv.weight.detach())
    l=torch.tensor([[[.1,.2],[.3,.4]]],requires_grad=True)
    ranking_loss(l,torch.tensor([[0,0,0,1,1]])).backward()
    assert l.grad[0,0,0]<0 and l.grad[0,1,1]>0
    print('SMOKE_PASS exact simulated W8A8 conv; trainable weights; correct pair gradient directions')

if __name__=='__main__': smoke()
