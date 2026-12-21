# Selective Machine Unlearning for Vision Transformers via Attention-Guided Contrastive Learning

## Overview

This repository provides the official PyTorch implementation of **Lethe** for our **ICLR 2027** paper.

**Yujia Tong, Tian Zhang, Ke Xu, Shengqian Qin, Yuze Wang, Jingling Yuan, Chuang Hu, Junhao Dong, Piotr Koniusz, and Yew-Soon Ong**<br>
*International Conference on Learning Representations (ICLR), 2027*

How can a vision transformer forget a particular training image while still recognizing other images of the same class? We found that masking a small fraction of the patches receiving the most attention can preserve classification accuracy while making it harder to identify training examples.

**Lethe** uses this observation to construct a contrastive learning objective for each image in the forget set.

1. **Identify and mask patches.** Average the last layer’s class-token attention across heads and zero out the top 5% of patches.
2. **Unlearn on the forget set.** Use the current model’s logits for the original image as the anchor. A frozen reference model produces positive logits from the masked image and negative logits from the original image. For two epochs, encourage the anchor to align more closely with the positive logits than with the negative logits.
3. **Fine-tune on the retain set.** Train for eight epochs using cross-entropy on the remaining labeled images.

## Results

On Tiny-ImageNet with 10% random forgetting, Lethe achieves the lowest **Average Gap (AG)** among the approximate methods compared in Table 2 of the paper across all eight architectures.

| Model family | Tiny | Small | Base |
| --- | ---: | ---: | ---: |
| ViT | 1.78 | 1.98 | 2.23 |
| DeiT | 2.79 | 1.10 | 0.57 |
| Swin | 1.69 | 1.96 | — |

AG is the mean absolute difference from **Retrain** across forget accuracy, retain accuracy, test accuracy, and the membership inference score, measured in percentage points. Lower is better. Retrain starts from the same pretrained weights as the original model and trains only on the retain set.

## Usage

The example below uses **ViT-T/16 on CIFAR-10** with 10% random forgetting. The commands use the released code’s defaults for the learning rates and require a CUDA-capable GPU.

### 1. Install dependencies

Use a clean Python 3.10 environment with a CUDA-enabled build of PyTorch 2.0.1 and torchvision 0.15.2.

```bash
git clone https://github.com/Green-Edge-AI-Group/Lethe.git
cd Lethe
python -m pip install -r requirements.txt timm==0.5.4 "pyarrow<21"
python -c "import torch, models, unlearn; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
```

The model definitions use the legacy `timm` helpers. The first run downloads CIFAR-10 and the pretrained ViT weights if they are not cached.

### 2. Train the original model

```bash
python main_train.py \
    --arch ViT-T-16 --dataset cifar10 --num_classes 10 \
    --data ./data --resize 224 --patch 16 \
    --gpu 0 --seed 1 --batch_size 128 \
    --epochs 10 --lr 2e-5 \
    --save_dir ./runs/original
```

The [CIFAR-10 loader](dataset.py) reserves 5,000 images for validation, leaving 45,000 training images. The latest checkpoint is saved to `./runs/original/0checkpoint.pth.tar`.

### 3. Run Lethe

Select `CON` in the [unlearning registry](unlearn/__init__.py). The example uses [main_forget.py](main_forget.py) so you can choose the GPU with `--gpu`.

```bash
python main_forget.py \
    --arch ViT-T-16 --dataset cifar10 --num_classes 10 \
    --data ./data --resize 224 --patch 16 \
    --gpu 0 --seed 1 --batch_size 128 \
    --model_path ./runs/original/0checkpoint.pth.tar \
    --unlearn CON --class_to_replace -1 --num_indexes_to_replace 4500 \
    --unlearn_epochs 10 --unlearn_lr 3e-5 \
    --save_dir ./runs/lethe
```

- `--class_to_replace -1` samples across all classes. The count of 4,500 leaves **40,500 retain images**.
- `--unlearn_epochs` sets the total budget. [Lethe](unlearn/contrastive.py) uses the first two epochs for contrastive learning and all remaining epochs for fine-tuning. The mask ratio is 0.05 and the temperature is 0.07.
- The active attention hook expects a class token and 16 × 16 patches, as in ViT-T/16 and DeiT-T/16. The Swin results above use the window-based masking variant described in Section 5.1 of the paper.

**Implementation note.** The original training script uses SGD. The released [unlearning loop](unlearn/impl.py) uses AdamW with cosine annealing and [refreshes the reference model](unlearn/contrastive.py) at the start of each epoch. The paper describes SGD and a fixed original model. The commands above illustrate the released implementation.

### 4. Inspect the results

The script prints accuracy on the forget, retain, validation, and test sets, then evaluates membership inference. It saves two files under `./runs/lethe/`.

| File | Contents |
| --- | --- |
| `CONcheckpoint.pth.tar` | Unlearned model weights and evaluation results |
| `CONeval_result.pth.tar` | Accuracy and membership inference results |

The printed MIA score is the fraction of forget images that the [confidence-based SVM](evaluation/SVC_MIA.py) classifies as non-members. Multiply this fraction by 100 before comparing it with the percentages in the paper.

## Related Work

Our group also studies machine unlearning for quantized neural networks in [MU-Q-MUL (ICCV 2025)](https://github.com/Green-Edge-AI-Group/MU-Q-MUL).

## Citation

If you use Lethe in your research, please cite our paper.

```bibtex
@inproceedings{tong2027lethe,
  title     = {Selective Machine Unlearning for Vision Transformers via Attention-Guided Contrastive Learning},
  author    = {Tong, Yujia and Zhang, Tian and Xu, Ke and Qin, Shengqian and
               Wang, Yuze and Yuan, Jingling and Hu, Chuang and Dong, Junhao and
               Koniusz, Piotr and Ong, Yew-Soon},
  booktitle = {International Conference on Learning Representations},
  year      = {2027}
}
```

## Acknowledgements

We thank the authors of [PyTorch Image Models](https://github.com/huggingface/pytorch-image-models), [ViT](https://github.com/google-research/vision_transformer), [DeiT](https://github.com/facebookresearch/deit), and [Swin Transformer](https://github.com/microsoft/Swin-Transformer) for sharing their implementations and pretrained weights.
