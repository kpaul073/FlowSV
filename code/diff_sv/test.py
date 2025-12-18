import os
import random
import importlib
import numpy as np
import torch
import torch.nn as nn

from models.modules import SEBasicBlock
from models.flow_denoiser import Denoiser as Denoiser
from models.transformer import Transformer
import torch.nn.functional as F
import torchaudio

import arguments
import trainers.flow_train as train
import data.data_loader as data
from data.voxceleb1 import VoxCeleb1
from data.voices import Voices
from optimizer.CosineAnnealingWarmUpRestarts import CosineAnnealingWarmUpRestarts
from models.flowsv import FlowSV, PreEmphasis
from log.controller import LogModuleController
from data.preprocessing import DataPreprocessor
import matplotlib.pyplot as plt

args = arguments.get_args()
if args['usable_gpu'] is None: 
    args['gpu_ids'] = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
else:
    args['gpu_ids'] = args['usable_gpu'].split(',')
args['device']='cpu'
model = FlowSV(args).to(args['device'])
path_bestmodel =  'results/FlowSV/FlowSV/FlowSV-batch160/model/Checkpoint_300_0.024655355248074898.pt'
best_model_dic = torch.load(path_bestmodel, map_location=args['device'])
def load_dict(args, model, dic):
    if len(args['gpu_ids']) <=1 and list(dic.keys())[0][:6] == 'module':
        new_dic = {}
        for key, value in zip(dic.keys(), dic.values()):
            new_dic[key[7:]] = value
        model.load_state_dict(new_dic, strict=False)
    else: model.load_state_dict(dic, strict=False)
    return model
model = load_dict(args, model, best_model_dic['model'])

audio, sr = torchaudio.load('00004.wav')
x = audio.to(args['device'])
print(x.shape)
x = x[:,80:160000]
# x = torch.cat([x, x], dim=0)
x = x.to(torch.float32).to(args['device'], non_blocking=True).view(-1, x.size(-1)) 
torchfbank = nn.Sequential(
            PreEmphasis(),            
            torchaudio.transforms.MelSpectrogram(sample_rate=args['samplerate'], n_fft=args['nfft'], win_length=args['winlen'], hop_length=args['winstep'], \
                                                 f_min = args['f_min'], f_max = args['f_max'], window_fn=args['winfunc'], n_mels=args['nfilts']),
            )
denoiser = Denoiser(args['nfilts'])

with torch.no_grad():
    x = torchfbank(x)+1e-6
    # print(x.shape)
    x = x.log()
    x = x - torch.mean(x, dim=-1, keepdim=True)
    org_x = x

z0_hat = denoiser(x, is_inference=True)
plt.imshow(x[0].numpy())
plt.show()
print(x)
print(z0_hat)
