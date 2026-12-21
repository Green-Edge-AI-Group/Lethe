import utils
import unlearn
import torch


if __name__=='__main__':
    if torch.cuda.is_available():
        torch.cuda.set_device(int(0))
        device = torch.device(f"cuda:{int(0)}")
    else:
        device = torch.device("cpu")
    checkpoint = utils.load_checkpoint(device, './result/ViT-T-16/cifar100/10', 'GA',filename="eval_result.pth.tar")
    print(checkpoint)