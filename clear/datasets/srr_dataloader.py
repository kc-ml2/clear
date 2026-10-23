import bisect
import warnings
import glob
import os
from PIL import Image
import random
import numpy as np

from torch import nn
import torch
from torchvision import transforms
from torch.utils import data as data
import torch.nn.functional as F

import pandas as pd
import sys
    




class SRRDataset(data.Dataset):
    def __init__(self, root_folders=None, is_train=False, image_size=256):
        super(SRRDataset, self).__init__()
        self.lr_list = []
        self.gt_list = []
        self.rf_list = []
        self.we_list = []

        if root_folders is None:
            raise ValueError("root_folders must point to a dataset folder "
                             "containing 'blended' and 'transmission_layer'.")
        root_folders = root_folders.split(',')
        if not is_train:
            root_folder = root_folders[0]
            lr_path = root_folder +'/blended'
            rf_path = root_folder +'/reflection_layer'
            gt_path = root_folder +'/transmission_layer'
            we_path = root_folder +'/weight_map_npy'

            self.lr_list += sorted(glob.glob(os.path.join(lr_path, '*.*')))
            self.rf_list += sorted(glob.glob(os.path.join(rf_path, '*.*')))
            self.gt_list += sorted(glob.glob(os.path.join(gt_path, '*.*')))
            self.we_list += sorted(glob.glob(os.path.join(we_path, '*.*')))
            # print(len(self.lr_list))
            

        assert len(self.lr_list) == len(self.gt_list)
        # assert len(self.lr_list) == len(self.lq_caption_path_list)

        self.img_preproc = transforms.Compose([       
            transforms.Resize((image_size, image_size)), transforms.ToTensor(),
        ])

    def __getitem__(self, index):

        gt_path = self.gt_list[index]
        gt_img = Image.open(gt_path).convert('RGB')
        gt_img = self.img_preproc(gt_img)
        
        lq_path = self.lr_list[index]
        lq_img = Image.open(lq_path).convert('RGB')
        lq_img = self.img_preproc(lq_img)

        try:
            rf_path = self.rf_list[index]
            rf_img = Image.open(rf_path).convert('RGB')
            rf_img = self.img_preproc(rf_img)
            we_path = self.we_list[index]
            we_img = np.load(we_path)
            we_img_3ch = np.repeat(we_img, 3, axis=2)
            we_img_3ch = self.img_preproc(Image.fromarray((we_img_3ch * 255).astype(np.uint8)))
            rf_valid = True
        except:
            rf_img = lq_img - gt_img
            rf_img = torch.clamp(rf_img, 0.0, 1.0)
            we_img = np.zeros((256, 256, 1), dtype=np.float32)
            we_img_3ch = np.repeat(we_img, 3, axis=2)
            we_img_3ch = self.img_preproc(Image.fromarray((we_img_3ch * 255).astype(np.uint8)))
            rf_valid = False

        example = {"imgs":{}}
        example['imgs']["u"] = lq_img.squeeze(0)
        example['imgs']["r"] = rf_img.squeeze(0)
        example['imgs']["clear"] = gt_img.squeeze(0)
        example["name"] = os.path.basename(gt_path).split('.')[0]
        example['imgs']["w"] = we_img_3ch.squeeze(0)
        example['rf_valid'] = rf_valid

        return example

    def __len__(self):
        return len(self.gt_list)

class SRRDatasetTest(data.Dataset):
    def __init__(self, root_folders=None, is_train=False, image_size=256):
        super(SRRDatasetTest, self).__init__()
        self.lr_list = []
        self.gt_list = []

        if root_folders is None:
            raise ValueError("root_folders must point to a dataset folder "
                             "containing 'blended' and 'transmission_layer'.")
        root_folders = root_folders.split(',')
        if not is_train:
            root_folder = root_folders[0]
            lr_path = root_folder +'/blended'
            gt_path = root_folder +'/transmission_layer'

            self.lr_list += sorted(glob.glob(os.path.join(lr_path, '*.*')))
            self.gt_list += sorted(glob.glob(os.path.join(gt_path, '*.*')))
            # print(len(self.lr_list))
            

        assert len(self.lr_list) == len(self.gt_list)
        # assert len(self.lr_list) == len(self.lq_caption_path_list)
        if image_size is None:
            self.img_preproc = transforms.Compose([       
            transforms.ToTensor(),
        ])
        else:
            self.img_preproc = transforms.Compose([       
                transforms.Resize((image_size, image_size)), transforms.ToTensor(),
            ])

    def __getitem__(self, index):

        gt_path = self.gt_list[index]
        gt_img = Image.open(gt_path).convert('RGB')
        gt_img = self.img_preproc(gt_img)
        
        lq_path = self.lr_list[index]
        lq_img = Image.open(lq_path).convert('RGB')
        lq_img = self.img_preproc(lq_img)

        example = {"imgs":{}}
        example['imgs']["u"] = lq_img.squeeze(0)
        example['imgs']["clear"] = gt_img.squeeze(0)
        example["name"] = os.path.basename(gt_path).split('.')[0]
        return example

    def __len__(self):
        return len(self.gt_list)
    

class SRRDatasetDRR(data.Dataset):
    def __init__(self, root_folders=None, is_train=False, image_size=256, bgr=False):
        super(SRRDatasetDRR, self).__init__()
        self.lr_list = []
        self.gt_list = []
        self.rf_list = []
        self.we_list = []
        self.bgr = bgr

        if root_folders is None:
            raise ValueError("root_folders must point to a dataset folder "
                             "containing 'blended' and 'transmission_layer'.")
        root_folders = root_folders.split(',')
        if not is_train:
            root_folder = root_folders[0]
            lr_path = root_folder +'/blended'
            # rf_path = root_folder +'/reflection_layer'
            gt_path = root_folder +'/transmission_layer'
            # we_path = root_folder +'/weight_map_npy'

            self.lr_list += sorted(glob.glob(os.path.join(lr_path, '*.*')))
            # self.rf_list += sorted(glob.glob(os.path.join(rf_path, '*.*')))
            self.gt_list += sorted(glob.glob(os.path.join(gt_path, '*.*')))
            # self.we_list += sorted(glob.glob(os.path.join(we_path, '*.*')))
            # print(len(self.lr_list))
            

        assert len(self.lr_list) == len(self.gt_list)
        # assert len(self.lr_list) == len(self.lq_caption_path_list)

        self.img_preproc = transforms.Compose([       
            transforms.Resize((image_size, image_size)), transforms.ToTensor(),
        ])
        self.image_transforms = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),  
            transforms.RandomVerticalFlip(p=0.5),    
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1), 
        ])
        self.alpha_range = [0.8, 1.0]
        self.beta_range = [0.4, 1.0]

    def convert_to_rgb(self, img):
        # PIL → NumPy (still BGR)
        arr = np.asarray(img)

        # BGR → RGB (channel swap)
        arr = arr[..., ::-1]

        # NumPy → PIL
        gt_img = Image.fromarray(arr, mode="RGB")
        return gt_img
    
    def __getitem__(self, index):

        gt_path = self.gt_list[index]
        gt_img = Image.open(gt_path).convert('RGB')
        if self.bgr:
            gt_img = self.convert_to_rgb(gt_img)
        gt_img = self.img_preproc(gt_img)
        
        lq_path = self.lr_list[index]
        lq_img = Image.open(lq_path).convert('RGB')
        if self.bgr:
            lq_img = self.convert_to_rgb(lq_img)
        lq_img = self.img_preproc(lq_img)

        rf_img = lq_img - gt_img
        rf_img = torch.clamp(rf_img, 0.0, 1.0)

        # Get dimensions from gt_img tensor (C, H, W)
        height, width = gt_img.shape[1], gt_img.shape[2]

        a = np.random.uniform(self.alpha_range[0], self.alpha_range[1])
        b = np.random.uniform(self.beta_range[0], self.beta_range[1])
        
        g1_img = np.ones((height, width, 1), dtype=np.float32) * a
        g1_img_3ch = np.repeat(g1_img, 3, axis=2)
        g1_img_3ch = self.img_preproc(Image.fromarray((g1_img_3ch * 255).astype(np.uint8)))

        g2_img = np.ones((height, width, 1), dtype=np.float32) * b
        g2_img_3ch = np.repeat(g2_img, 3, axis=2)
        g2_img_3ch = self.img_preproc(Image.fromarray((g2_img_3ch * 255).astype(np.uint8)))

        seed = torch.random.seed()
        torch.manual_seed(seed)
        lq_img = self.image_transforms(lq_img)
        torch.manual_seed(seed)
        gt_img = self.image_transforms(gt_img)
        torch.manual_seed(seed)
        rf_img = self.image_transforms(rf_img)
        torch.manual_seed(seed)
        g1_img_3ch = self.image_transforms(g1_img_3ch)
        torch.manual_seed(seed)
        g2_img_3ch = self.image_transforms(g2_img_3ch)
        torch.manual_seed(seed)

        example = {"imgs":{}}
        example['imgs']["u"] = lq_img.squeeze(0)
        example['imgs']["clear"] = gt_img.squeeze(0)   
        example['imgs']["r"] = rf_img.squeeze(0)         
        example['imgs']["g1"] = g1_img_3ch.squeeze(0)
        example['imgs']["g2"] = g2_img_3ch.squeeze(0)

        example["name"] = os.path.basename(gt_path).split('.')[0]
        return example

    def __len__(self):
        return len(self.gt_list)

class SRRDatasetTestDRR(data.Dataset):
    def __init__(self, root_folders=None, is_train=False, image_size=256):
        super(SRRDatasetTestDRR, self).__init__()
        self.lr_list = []
        self.gt_list = []

        if root_folders is None:
            raise ValueError("root_folders must point to a dataset folder "
                             "containing 'blended' and 'transmission_layer'.")
        root_folders = root_folders.split(',')
        if not is_train:
            root_folder = root_folders[0]
            lr_path = root_folder +'/blended'
            gt_path = root_folder +'/transmission_layer'

            self.lr_list += sorted(glob.glob(os.path.join(lr_path, '*.*')))
            self.gt_list += sorted(glob.glob(os.path.join(gt_path, '*.*')))
            # print(len(self.lr_list))
            

        assert len(self.lr_list) == len(self.gt_list)
        # assert len(self.lr_list) == len(self.lq_caption_path_list)
        if image_size is None:
            self.img_preproc = transforms.Compose([       
            transforms.ToTensor(),
        ])
        else:
            self.img_preproc = transforms.Compose([       
                transforms.Resize((image_size, image_size)), transforms.ToTensor(),
            ])

    def __getitem__(self, index):

        gt_path = self.gt_list[index]
        gt_img = Image.open(gt_path).convert('RGB')
        gt_img = self.img_preproc(gt_img)
        
        lq_path = self.lr_list[index]
        lq_img = Image.open(lq_path).convert('RGB')
        lq_img = self.img_preproc(lq_img)

        rf_img = lq_img - gt_img
        rf_img = torch.clamp(rf_img, 0.0, 1.0)

        example = {"imgs":{}}
        example['imgs']["u"] = lq_img.squeeze(0)
        example['imgs']["clear"] = gt_img.squeeze(0)
        example['imgs']["r"] = rf_img.squeeze(0)
        example["name"] = os.path.basename(gt_path).split('.')[0]
        return example

    def __len__(self):
        return len(self.gt_list)



class BaseDataset(object):
    """An abstract class representing a Dataset.

    All other datasets should subclass it. All subclasses should override
    ``__len__``, that provides the size of the dataset, and ``__getitem__``,
    supporting integer indexing in range from 0 to len(self) exclusive.
    """

    def __getitem__(self, index):
        raise NotImplementedError

    def __len__(self):
        raise NotImplementedError

    def __add__(self, other):
        return SRRConcatDataset([self, other])

    def reset(self):
        return SRRConcatDataset([dataset.reset() for dataset in self.datasets])


class SRRConcatDataset(BaseDataset):
    """
    Dataset to concatenate multiple datasets.
    Purpose: useful to assemble different existing datasets, possibly
    large-scale datasets as the concatenation operation is done in an
    on-the-fly manner.

    Arguments:
        datasets (sequence): List of datasets to be concatenated
    """

    @staticmethod
    def cumsum(sequence):
        r, s = [], 0
        for e in sequence:
            l = len(e)
            r.append(l + s)
            s += l
        return r

    def __init__(self, datasets):
        super(SRRConcatDataset, self).__init__()
        assert len(datasets) > 0, 'datasets should not be an empty iterable'
        self.datasets = list(datasets)
        self.cumulative_sizes = self.cumsum(self.datasets)

    def __len__(self):
        return self.cumulative_sizes[-1]

    def __getitem__(self, idx):
        dataset_idx = bisect.bisect_right(self.cumulative_sizes, idx)
        if dataset_idx == 0:
            sample_idx = idx
        else:
            sample_idx = idx - self.cumulative_sizes[dataset_idx - 1]
        return self.datasets[dataset_idx][sample_idx]

    @property
    def cummulative_sizes(self):
        warnings.warn("cummulative_sizes attribute is renamed to "
                      "cumulative_sizes", DeprecationWarning, stacklevel=2)
        return self.cumulative_sizes


