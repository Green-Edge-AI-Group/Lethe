import torch
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
from sklearn.svm import SVC
import utils
import arg_parser
import evaluation
from copy import deepcopy
import copy
from collections import OrderedDict
import matplotlib.pyplot as plt
from PIL import Image
import os


def get_attention_masks(model, imgs, patch_size=16, topk_ratio=0.1):
    """Extract final-layer ViT CLS attention weights and generate a mask."""
    attentions = []
    

    def hook_fn(module, input, output):
        attentions.append(input[0].detach())
    
    handle = model.blocks[-1].attn.attn_drop.register_forward_hook(hook_fn)
    
    with torch.no_grad():
        _ = model(imgs)
    handle.remove()
    

    attn_weights = attentions[0].softmax(dim=-1)
    cls_attn = attn_weights[:, :, 0, 1:]
    cls_attn = cls_attn.mean(dim=1)
    

    B, N = cls_attn.shape
    k = int(topk_ratio * N)
    topk_indices = torch.topk(cls_attn, k, dim=-1).indices
    
    mask = torch.zeros(B, N, dtype=torch.bool, device=imgs.device)
    mask.scatter_(1, topk_indices, True)
    return mask


def mask_images(images, masks, patch_size=16, mode='noise'):
    """Generate masked images from an attention mask."""
    B, C, H, W = images.shape
    ph, pw = H // patch_size, W // patch_size
    device = images.device
    

    masks = masks.to(device).view(B, ph, pw)
    

    masks = masks.unsqueeze(-1).expand(-1, -1, -1, patch_size)
    masks = masks.unsqueeze(-2).expand(-1, -1, -1, patch_size, -1)
    masks = masks.permute(0, 1, 3, 2, 4).reshape(B, H, W).unsqueeze(1)  # [B, 1, H, W]
    

    if mode == 'zero':
        masked = images * (~masks)
    elif mode == 'noise':
        noise = torch.randn_like(images) * 0.5
        masked = torch.where(masks, noise, images)
    return masked


def save_image(tensor, save_path):
    """Save an image at its original size."""

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    

    img_tensor = tensor.clone().cpu()
    

    if img_tensor.ndim == 3:
        img_np = img_tensor.numpy().transpose(1, 2, 0)
    else:
        img_np = img_tensor.numpy()[0].transpose(1, 2, 0)
    

    img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min() + 1e-8)
    

    img_pil = Image.fromarray((img_np * 255).astype(np.uint8))
    img_pil.save(save_path)
    print(f"Saved: {save_path}")


def compute_masked_mia_confidence(model, shadow_train_loader, shadow_test_loader, masked_loader):
    """Compute membership inference attack confidence for masked samples."""
    mia_results = evaluation.SVC_MIA(
        shadow_train=shadow_train_loader,
        shadow_test=shadow_test_loader,
        target_train=None,
        target_test=masked_loader,
        model=model
    )
    return mia_results["confidence"]


def main():

    args = arg_parser.parse_args()
    

    if args.seed:
        utils.setup_seed(args.seed)
    seed = args.seed
    

    (model, train_loader_full, val_loader, test_loader, marked_loader) = utils.setup_model_dataset(args)
    model = model.cuda()
    

    checkpoint = torch.load(args.model_path, weights_only=False)
    if "state_dict" in checkpoint.keys():
        checkpoint = checkpoint["state_dict"]
    model.load_state_dict(checkpoint, strict=False)
    print("Model loaded.")
    

    def replace_loader_dataset(dataset, batch_size=args.batch_size, seed=1, shuffle=True):
        utils.setup_seed(seed)
        return torch.utils.data.DataLoader(
            dataset, batch_size=batch_size, num_workers=0, pin_memory=True, shuffle=shuffle
        )
    

    forget_dataset = copy.deepcopy(marked_loader.dataset)
    if args.dataset == "svhn":
        try:
            marked = forget_dataset.targets < 0
        except:
            marked = forget_dataset.labels < 0
        forget_dataset.data = forget_dataset.data[marked]
        try:
            forget_dataset.targets = -forget_dataset.targets[marked] - 1
        except:
            forget_dataset.labels = -forget_dataset.labels[marked] - 1
        forget_loader = replace_loader_dataset(forget_dataset, seed=seed, shuffle=True)
        
        retain_dataset = copy.deepcopy(marked_loader.dataset)
        try:
            marked = retain_dataset.targets >= 0
        except:
            marked = retain_dataset.labels >= 0
        retain_dataset.data = retain_dataset.data[marked]
        try:
            retain_dataset.targets = retain_dataset.targets[marked]
        except:
            retain_dataset.labels = retain_dataset.labels[marked]
        retain_loader = replace_loader_dataset(retain_dataset, seed=seed, shuffle=True)
        assert len(forget_dataset) + len(retain_dataset) == len(train_loader_full.dataset)
    else:

        try:
            marked = forget_dataset.targets < 0
            forget_dataset.data = forget_dataset.data[marked]
            forget_dataset.targets = -forget_dataset.targets[marked] - 1
            forget_loader = replace_loader_dataset(forget_dataset, seed=seed, shuffle=True)
            
            retain_dataset = copy.deepcopy(marked_loader.dataset)
            marked = retain_dataset.targets >= 0
            retain_dataset.data = retain_dataset.data[marked]
            retain_dataset.targets = retain_dataset.targets[marked]
            retain_loader = replace_loader_dataset(retain_dataset, seed=seed, shuffle=True)
            assert len(forget_dataset) + len(retain_dataset) == len(train_loader_full.dataset)
        except:
            marked = forget_dataset.targets < 0
            forget_dataset.imgs = forget_dataset.imgs[marked]
            forget_dataset.targets = -forget_dataset.targets[marked] - 1
            forget_loader = replace_loader_dataset(forget_dataset, seed=seed, shuffle=True)
            
            retain_dataset = copy.deepcopy(marked_loader.dataset)
            marked = retain_dataset.targets >= 0
            retain_dataset.imgs = retain_dataset.imgs[marked]
            retain_dataset.targets = retain_dataset.targets[marked]
            retain_loader = replace_loader_dataset(retain_dataset, seed=seed, shuffle=True)
            assert len(forget_dataset) + len(retain_dataset) == len(train_loader_full.dataset)
    

    print(f"Retain dataset size: {len(retain_dataset)}")
    print(f"Forget dataset size: {len(forget_dataset)}")
    unlearn_data_loaders = OrderedDict(
        retain=retain_loader, forget=forget_loader, val=val_loader, test=test_loader
    )
    

    test_len = len(test_loader.dataset)
    shadow_train = torch.utils.data.Subset(retain_dataset, list(range(test_len)))
    shadow_train_loader = torch.utils.data.DataLoader(
        shadow_train, batch_size=args.batch_size, shuffle=False
    )
    

    os.makedirs("./images/original", exist_ok=True)
    os.makedirs("./images/masked", exist_ok=True)
    

    model.eval()
    with torch.no_grad():
        for batch_idx, (imgs, labels) in enumerate(tqdm(test_loader, desc="Processing test images")):
            imgs = imgs.cuda()
            batch_size = imgs.size(0)
            
            for idx in range(batch_size):

                global_idx = batch_idx * args.batch_size + idx
                if global_idx >= len(test_loader.dataset):
                    continue
                

                label = labels[idx].item()
                original_path = f"./images/original/test_{global_idx}_label{label}.png"
                save_image(imgs[idx], original_path)
                

                single_img = imgs[idx].unsqueeze(0)
                mask = get_attention_masks(model, single_img, topk_ratio=0.05)
                masked_img = mask_images(single_img, mask, mode='zero')
                

                masked_path = f"./images/masked/test_{global_idx}_label{label}_masked.png"
                save_image(masked_img[0], masked_path)
    

    def eval_accuracy(loader):
        correct = 0
        total = 0
        for imgs, labels in tqdm(loader, desc="Evaluating accuracy"):
            imgs, labels = imgs.cuda(), labels.cuda()
            outputs = model(imgs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        return correct / total
    
    print(f"Original-image test accuracy: {eval_accuracy(test_loader):.4f}")
    

    # original_mia = evaluation.SVC_MIA(
    #     shadow_train=shadow_train_loader,
    #     shadow_test=test_loader,
    #     target_train=None,
    #     target_test=forget_loader,
    #     model=model,
    # )



if __name__ == '__main__':
    main()
