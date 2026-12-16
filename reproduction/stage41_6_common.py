# -*- coding: utf-8 -*-
"""Frozen GI route semantics; exactly the Stage41.4E forward expression.
No model architecture file is modified. Only selected condition-copy gradients change.
"""
import torch
import torch.nn.functional as F
ROUTES=('enhanced','low','illum_feature','illum_map')
ALPHAS={
 'All_A000':(0.,0.,0.,0.),
 'All_A025':(.25,.25,.25,.25),
 'All_A050':(.50,.50,.50,.50),
 'All_A075':(.75,.75,.75,.75),
 'All_A100':(1.,1.,1.,1.),
 'FeatureOnly_Hard':(0.,0.,1.,0.),
 'EnhancedOnly_Hard':(1.,0.,0.,0.),
 'MapOnly_Hard':(0.,0.,0.,1.),
}

def route_transform(t,alpha):
    # The forward is always exactly t (up to floating-point rounding);
    # the input gradient is 1-alpha. This is NOT a new gradient operator.
    if alpha==0.: return t
    if alpha==1.: return t.detach()
    return t.detach()+(1.-alpha)*(t-t.detach())

def make_forward(key):
    assert key in ALPHAS
    alphas=ALPHAS[key]
    def forward(self,enhanced_img,low_img,illu_fea,illu_map):
        ec,lc,fc,mc=[route_transform(t,a) for t,a in zip(
            (enhanced_img,low_img,illu_fea,illu_map),alphas)]
        local_mean=F.avg_pool2d(ec,kernel_size=self.pool_size,stride=1,
            padding=self.pool_size//2,count_include_pad=False)
        hi=ec-local_mean
        image_feature=self.image_encoder(torch.cat([ec,hi],dim=1))
        illumination_feature=self.illumination_encoder(fc)
        noise_feature=self.noise_fusion(torch.cat([image_feature,illumination_feature],dim=1))
        predicted_noise=self.noise_out(noise_feature)
        darkness=(1.0-lc.mean(dim=1,keepdim=True)).clamp(0.,1.)
        gain=torch.tanh(mc.abs().mean(dim=1,keepdim=True))
        learned=self.gate(torch.cat([fc,darkness,gain],dim=1))
        confidence,signal=self._local_noise_reliability(ec)
        protect=self._structure_protection(ec,signal)
        safe=learned*darkness*confidence*protect
        bounded=self.noise_bound*torch.tanh(predicted_noise/self.noise_bound)
        return enhanced_img-self.current_scale()*safe*bounded
    return forward
