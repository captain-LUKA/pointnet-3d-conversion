import argparse
import torch
from torch.utils.data import DataLoader
from src.dataset import ModelNet, RandomRotateTransform, RandomJitterTransform, ScaleTransform
from src.model import PointNet, SmallNet, Encoder, Decoder
from src.train_classify import train_net as train_classify
from src.train_reconstruct import train_ae as train_reconstruct

def get_dataloaders(datadir, batch_size, n_points):
    transform = None
    # Use augmentation for training loaders
    train_transform = torch.nn.Sequential() if False else None
    transform = None
    train_data = ModelNet(datadir, mode='train', n_points=n_points, transform=None)
    test_data = ModelNet(datadir, mode='test', n_points=n_points, transform=None)

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader

def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Using device:', device)

    train_loader, test_loader = get_dataloaders(args.data_dir, args.batch_size, args.n_points)

    # Classification (PointNet)
    print('\n=== Classification: PointNet ===')
    net = PointNet().to(device)
    net, _ = train_classify(net, args.epochs, train_loader, test_loader, device, lr=args.lr)

    # Reconstruction (Autoencoder)
    print('\n=== Reconstruction: Autoencoder ===')
    enc = Encoder(bottleneck_size=1024).to(device)
    dec = Decoder(output_points=args.n_points).to(device)
    enc, dec, _ = train_reconstruct(enc, dec, args.epochs, train_loader, test_loader, device, lr=args.lr)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='./modelnet40-normal_numpy/')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--n_points', type=int, default=2048)
    parser.add_argument('--lr', type=float, default=1e-4)
    args = parser.parse_args()
    main(args)
