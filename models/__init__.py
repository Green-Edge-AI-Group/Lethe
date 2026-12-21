from .vit import *
from .deit import *
from .vit_sa import *
from .swin_transformer import *
model_dict = {
    'ViT-B-16':vit_base_patch16_224,
    'ViT-S-16':vit_small_patch16_224,
    'ViT-T-16':vit_tiny_patch16_224,
    'DeiT-S-16':deit_small_patch16_224,
    'DeiT-T-16':deit_tiny_patch16_224,
    'DeiT-B-16':deit_base_patch16_224,
    'Swin-T-4': swin_tiny_patch4_window7_224,
    'Swin-S-4': swin_small_patch4_window7_224,
    'Swin-B-4': swin_base_patch4_window7_224,
    'SA-ViT-T-16': SA_vit_tiny_patch16_224
}
