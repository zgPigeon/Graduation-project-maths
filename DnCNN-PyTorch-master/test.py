import cv2
import os
import argparse
import glob
import numpy as np
import torch
import torch.nn as nn
from models import DnCNN
from utils import *

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

parser = argparse.ArgumentParser(description="DnCNN_Test")
parser.add_argument("--num_of_layers", type=int, default=17, help="Number of total layers")
parser.add_argument("--logdir", type=str, default="logs", help='path of log files')
parser.add_argument("--test_data", type=str, default='Set12', help='test on Set12 or Set68')
parser.add_argument("--test_noiseL", type=float, default=25, help='noise level used on test set')
opt = parser.parse_args()

def normalize(data):
    return data/255.

def main():
    # Build model
    print('Loading model ...\n')
    net = DnCNN(channels=1, num_of_layers=opt.num_of_layers)
    model = net.to(device)

    # 加载 state_dict，注意 map_location 要设置为 device
    state_dict = torch.load(os.path.join(opt.logdir, 'net.pth'), map_location=device)
    # 处理 'module.' 前缀（如果模型保存时带 module.）
    from collections import OrderedDict
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        name = k[7:] if k.startswith('module.') else k
        new_state_dict[name] = v
    model.load_state_dict(new_state_dict)
    model.eval()
    # load data info
    print('Loading data info ...\n')
    files_source = glob.glob(os.path.join('data', opt.test_data, '*.png'))
    files_source.sort()
    # process data
    psnr_test = 0
    for f in files_source:
        # image
        Img = cv2.imread(f)
        Img = normalize(np.float32(Img[:,:,0]))
        Img = np.expand_dims(Img, 0)
        Img = np.expand_dims(Img, 1)
        ISource = torch.Tensor(Img).to(device)
        noise = torch.FloatTensor(ISource.size()).normal_(mean=0, std=opt.test_noiseL / 255.).to(device)
        INoisy = ISource + noise
        with torch.no_grad():
            outputs = []

            # 1. 原图
            out = torch.clamp(INoisy - model(INoisy), 0., 1.)
            outputs.append(out)

            # 2. 左右翻转
            noisy_flip = torch.flip(INoisy, dims=[3])
            out_flip = torch.clamp(noisy_flip - model(noisy_flip), 0., 1.)
            out_flip = torch.flip(out_flip, dims=[3])
            outputs.append(out_flip)

            # 3. 上下翻转
            noisy_flip = torch.flip(INoisy, dims=[2])
            out_flip = torch.clamp(noisy_flip - model(noisy_flip), 0., 1.)
            out_flip = torch.flip(out_flip, dims=[2])
            outputs.append(out_flip)

            # 4. 旋转90°
            noisy_rot = torch.rot90(INoisy, 1, [2, 3])
            out_rot = torch.clamp(noisy_rot - model(noisy_rot), 0., 1.)
            out_rot = torch.rot90(out_rot, -1, [2, 3])
            outputs.append(out_rot)

            # 平均
            Out = torch.mean(torch.stack(outputs), dim=0)
        psnr = batch_PSNR(Out, ISource, 1.)
        psnr_test += psnr
        print("%s PSNR %f" % (f, psnr))
    psnr_test /= len(files_source)
    print("\nPSNR on test data %f" % psnr_test)

if __name__ == "__main__":
    main()
