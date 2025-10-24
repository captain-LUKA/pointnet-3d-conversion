import numpy as np
import matplotlib.pyplot as plt

def plot_3d_point_cloud(x, y, z, show_axis=False, in_u_sphere=False, marker='.', s=8, alpha=.8,
                        figsize=(6,6), elev=10, azim=240, axis=None, title=None, *args, **kwargs):
    if axis is None:
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection='3d')
    else:
        ax = axis
        fig = axis

    if title is not None:
        plt.title(title)

    sc = ax.scatter(x, y, z, marker=marker, s=s, alpha=alpha, *args, **kwargs)
    ax.view_init(elev=azim, azim=azim)

    if in_u_sphere:
        ax.set_xlim3d(-0.5, 0.5)
        ax.set_ylim3d(-0.5, 0.5)
        ax.set_zlim3d(-0.5, 0.5)
    else:
        miv = 0.7 * np.min([np.min(x), np.min(y), np.min(z)])
        mav = 0.7 * np.max([np.max(x), np.max(y), np.max(z)])
        ax.set_xlim(miv, mav)
        ax.set_ylim(miv, mav)
        ax.set_zlim(miv, mav)
        plt.tight_layout()

    if not show_axis:
        plt.axis('off')

    if 'c' in kwargs:
        plt.colorbar(sc)

    return fig

def plot_two_pc(pc1, pc2, title1='', title2=''):
    fig = plt.figure(figsize=(10, 5))

    ax = fig.add_subplot(121, projection='3d')
    _ = plot_3d_point_cloud(pc1[:, 0], pc1[:, 1], pc1[:, 2], axis=ax, azim=45)
    ax.set_title(title1)

    ax = fig.add_subplot(122, projection='3d')
    _ = plot_3d_point_cloud(pc2[:, 0], pc2[:, 1], pc2[:, 2], axis=ax, azim=45)
    ax.set_title(title2)

    plt.show()

import torch
import torch.nn as nn
import numpy as np

class ChamferDistance(nn.Module):
    def __init__(self):
        super().__init__()

    def batch_pairwise_dist(self, a, b):
        x, y = a, b
        bs, num_points, points_dim = x.size()
        xx = torch.bmm(x, x.transpose(2, 1))
        yy = torch.bmm(y, y.transpose(2, 1))
        zz = torch.bmm(x, y.transpose(2, 1))
        diag_ind = torch.arange(0, num_points).type(torch.LongTensor).to(x.device)

        rx = xx[:, diag_ind, diag_ind].unsqueeze(1).expand_as(xx)
        ry = yy[:, diag_ind, diag_ind].unsqueeze(1).expand_as(yy)
        P = (rx.transpose(2, 1) + ry - 2 * zz)
        return P

    def forward(self, input, target):
        dist = self.batch_pairwise_dist(input, target)
        values_1, indices = dist.min(dim=1)
        values_2, indices = dist.min(dim=2)
        return torch.sum(values_1, dim=1) + torch.sum(values_2, dim=1)
