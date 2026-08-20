"""
    Non-Local Spatial Propagation Network for Depth Completion
    Jinsun Park, Kyungdon Joo, Zhe Hu, Chi-Kuei Liu and In So Kweon

    European Conference on Computer Vision (ECCV), Aug 2020

    Project Page : https://github.com/zzangjinsun/NLSPN_ECCV20
    Author : Jinsun Park (zzangjinsun@kaist.ac.kr)

    ======================================================================

    BaseSummary implementation

    If you want to implement a new summary interface,
    it should inherit from the BaseSummary class.
"""


from importlib import import_module
import os
import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
from torch.utils.tensorboard import SummaryWriter
import numpy as np


def get(args):
    summary_name = args.model_name + 'Summary'
    module_name = 'summary.' + summary_name.lower()
    module = import_module(module_name)

    return getattr(module, summary_name)


class BaseSummary(SummaryWriter):
    def __init__(self, log_dir, mode, args, is_final_test=False):
        super(BaseSummary, self).__init__(log_dir=log_dir + '/' + mode)

        self.log_dir = log_dir
        self.mode = mode
        self.args = args

        self.loss = []
        self.metric = []

        # 如果是最终test（训练完成后的测试），使用单独的文件名
        if mode == 'test' and is_final_test:
            self.f_loss = '{}/loss_test_final.txt'.format(log_dir)
            self.f_metric = '{}/metric_test_final.txt'.format(log_dir)
        else:
            self.f_loss = '{}/loss_{}.txt'.format(log_dir, mode)
            self.f_metric = '{}/metric_{}.txt'.format(log_dir, mode)

        # 只在第一次创建时清空文件（train/val模式）
        # test模式的inline_test会追加，final_test会创建新文件
        if mode in ['train', 'val'] or (mode == 'test' and is_final_test):
            f_tmp = open(self.f_loss, 'w')
            f_tmp.close()
            f_tmp = open(self.f_metric, 'w')
            f_tmp.close()
        else:
            # test模式的inline_test：如果文件不存在则创建，否则追加
            if not os.path.exists(self.f_loss):
                f_tmp = open(self.f_loss, 'w')
                f_tmp.close()
            if not os.path.exists(self.f_metric):
                f_tmp = open(self.f_metric, 'w')
                f_tmp.close()

    def add(self, loss=None, metric=None):
        # loss and metric should be numpy arrays
        if loss is not None:
            self.loss.append(loss.data.cpu().numpy())
        if metric is not None:
            self.metric.append(metric.data.cpu().numpy())

    def update(self, global_step, sample, output):
        self.loss = np.concatenate(self.loss, axis=0)
        self.metric = np.concatenate(self.metric, axis=0)

        self.loss = np.mean(self.loss, axis=0)
        self.metric = np.mean(self.metric, axis=0)

        # Do update

        self.reset()
        pass

    def make_dir(self, epoch, idx):
        pass

    def save(self, epoch, idx, sample, output):
        pass
