
"""Multi-stage lesion-guided QDRNet."""
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
import config as C
from model.backbone import BottleneckProjection
from model.quantum_layer import build_interaction_layer

def pooled_mask(m, size):
    """Preserve both high-confidence peaks and local average probability.
    Unlike bilinear resize, max pooling cannot skip a one-pixel lesion peak.
    """
    return torch.cat((F.adaptive_max_pool2d(m, size),
                      F.adaptive_avg_pool2d(m, size)), dim=1)

class MaskPyramid(nn.Module):
    """Compact lesion stream; raw-map skip at EVERY scale avoids losing peaks
    solely because earlier convolutions/poolings suppressed them."""
    def __init__(self):
        super().__init__()
        def block(cin, cout):
            return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                                 nn.SiLU(),
                                 nn.Conv2d(cout, cout, 3, padding=1, bias=False),
                                 nn.SiLU())
        self.s1 = block(10, 24)
        self.s2 = block(24+10, 32)
        self.s3 = block(32+10, 48)
    def forward(self, masks, sizes=((64,64),(32,32),(16,16))):
        m1,m2,m3 = [pooled_mask(masks, s) for s in sizes]
        a = self.s1(m1)
        b = self.s2(torch.cat((F.adaptive_max_pool2d(a, sizes[1]), m2), 1))
        c = self.s3(torch.cat((F.adaptive_max_pool2d(b, sizes[2]), m3), 1))
        return a,b,c

class LesionCBAM(nn.Module):
    """Cross-stream channel/spatial attention.
    Generate both gates from the lesion stream; apply to the image stream.
    No image-derived CBAM and no (1+sigmoid) residual amplification.
    A small-weight/high-bias initialization starts close to (not exactly)
    identity, protecting pretrained features at the beginning of training.
    A genuinely blank mask bypasses the gates exactly.
    """
    def __init__(self, lesion_ch, image_ch, reduction=16):
        super().__init__()
        self.proj=nn.Conv2d(lesion_ch,image_ch,1,bias=False)
        mid=max(4,image_ch//reduction)
        self.channel=nn.Sequential(nn.Conv2d(image_ch,mid,1),
                                   nn.ReLU(),
                                   nn.Conv2d(mid,image_ch,1))
        self.spatial=nn.Conv2d(2,1,7,padding=3,bias=True)
        # The shared MLP is evaluated twice; bias 1.5 + 1.5 gives ~sigmoid(3).
        nn.init.normal_(self.channel[-1].weight, std=1e-3)
        nn.init.constant_(self.channel[-1].bias, 1.5)
        nn.init.normal_(self.spatial.weight, std=1e-3)
        nn.init.constant_(self.spatial.bias, 3.0)

    def forward(self, image, lesion, present):
        assert image.shape[-2:]==lesion.shape[-2:], (image.shape,lesion.shape)
        v=self.proj(lesion)
        a=torch.sigmoid(self.channel(v.mean((2,3),keepdim=True)) +
                        self.channel(v.amax((2,3),keepdim=True)))
        v_ch=v*a
        s=torch.sigmoid(self.spatial(torch.cat((v_ch.mean(1,keepdim=True),
                                               v_ch.amax(1,keepdim=True)),1)))
        # True per-image zero-map fallback is exact identity, not sigmoid(0)=0.5.
        return torch.where(present,image*a*s,image)

class MultiStageQDRNet(nn.Module):
    """512px EfficientNet-B0 with cross-stream attention at 64/32/16px.
    Preserve the revision's GAP/MLP bottleneck as 64D, but remove 64→4→64.
    The interaction changes only 64D→64D; head is identical in both modes.
    """
    def __init__(self, interaction="hadamard", width=64, no_masks=False, pretrained=True):
        super().__init__()
        assert C.CLASSIFIER_DIM==width==64, "This controlled pilot uses 64D."
        assert interaction in ("hadamard","linear","identity")
        self.no_masks=bool(no_masks)
        self.backbone=nn.Module()
        self.backbone.features=efficientnet_b0(
            weights=EfficientNet_B0_Weights.DEFAULT if pretrained else None).features
        self.mask_pyramid=MaskPyramid()
        self.attention=nn.ModuleList([LesionCBAM(24,40),LesionCBAM(32,112),
                                      LesionCBAM(48,1280)])
        self.bottleneck=BottleneckProjection(in_channels=1280)
        self.head=nn.Sequential(nn.Linear(width,width),nn.GELU(),
                                nn.LayerNorm(width),nn.Dropout(C.DROPOUT),
                                nn.Linear(width,C.NUM_CLASSES))
        # Construction of different interaction layers must not perturb the
        # RNG state for shared module initialization or the training sampler.
        with torch.random.fork_rng(devices=[]):
            self.interaction=build_interaction_layer(interaction,width)

    def forward(self, fundus, masks):
        assert fundus.ndim==4 and fundus.shape[1:]==(3,512,512)
        assert masks.ndim==4 and masks.shape[1:]==(5,256,256)
        x=fundus
        if not self.no_masks:
            pyramid=self.mask_pyramid(masks)
            present=masks.amax((1,2,3),keepdim=True)>0
        j=0
        for i,stage in enumerate(self.backbone.features):
            x=stage(x)
            # Stage 3: 40×64×64; 5: 112×32×32; 8: 1280×16×16.
            if not self.no_masks and i in (3,5,8):
                x=self.attention[j](x,pyramid[j],present)
                j+=1
        z=self.bottleneck(x)
        return self.head(self.interaction(z))
