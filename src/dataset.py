import numpy as np
import torch.utils.data as torch_data
from os.path import join
from torchvision import transforms

class ModelNet(torch_data.Dataset):
    classes = {
        'airplane': 0, 'bathtub': 1, 'bed': 2, 'bench': 3,
        'bookshelf': 4, 'bottle': 5, 'bowl': 6, 'car': 7,
        'chair': 8, 'cone': 9, 'cup': 10, 'curtain': 11,
        'desk': 12, 'door': 13, 'dresser': 14, 'flower_pot': 15,
        'glass_box': 16, 'guitar': 17, 'keyboard': 18, 'lamp': 19,
        'laptop': 20, 'mantel': 21, 'monitor': 22, 'night_stand': 23,
        'person': 24, 'piano': 25, 'plant': 26, 'radio': 27,
        'range_hood': 28, 'sink': 29, 'sofa': 30, 'stairs': 31,
        'stool': 32, 'table': 33, 'tent': 34, 'toilet': 35,
        'tv_stand': 36, 'vase': 37, 'wardrobe': 38, 'xbox': 39
    }

    def __init__(self, root, mode='train', n_points=1024, transform=None):
        super().__init__()
        self.root = root
        self.n_points = n_points
        self.transform = transform

        if mode == 'train':
            self.files = np.loadtxt(join(root, 'modelnet40_train.txt'), dtype=str)
        else:
            self.files = np.loadtxt(join(root, 'modelnet40_test.txt'), dtype=str)

        # Pre-generate indices for sampling points per file to keep deterministic shape
        self.choice_idx = [np.random.choice(10000, self.n_points, replace=False) for _ in range(self.__len__())]

    def load_npy(self, f, idx):
        f = join(self.root, f)
        data = np.load(f)
        pc = data[:, :3]
        pc = pc[self.choice_idx[idx], :]
        if self.transform is not None:
            pc = self.transform(pc)
        return pc

    def __getitem__(self, idx):
        f = self.files[idx]
        cls = '_'.join(f.split('_')[:-1])
        f = '%s/%s.npy' % (cls, f)
        pc = self.load_npy(f, idx)
        return pc, self.classes[cls]

    def __len__(self):
        return len(self.files)

# Transforms used in the original Colab
class RandomJitterTransform(object):
    def __init__(self, sigma=0.01, clip=0.05):
        self.sigma = sigma
        self.clip = clip

    def __call__(self, data):
        N, C = data.shape
        jittered_data = np.clip(self.sigma * np.random.randn(N, C), -1 * self.clip, self.clip)
        jittered_data += data
        return np.float32(jittered_data)

class RandomRotateTransform(object):
    def __call__(self, data):
        rotation_angle = np.random.uniform() * 2 * np.pi
        cosval = np.cos(rotation_angle)
        sinval = np.sin(rotation_angle)
        rotation_matrix = np.array([[cosval, 0, sinval],
                                    [0, 1, 0],
                                    [-sinval, 0, cosval]])
        rotated_data = np.dot(data.reshape((-1, 3)), rotation_matrix)
        return np.float32(rotated_data)

class ScaleTransform(object):
    def __call__(self, data):
        data = (data - data.min(axis=0)) / (data.max(axis=0) - data.min(axis=0))
        return np.float32(data)
