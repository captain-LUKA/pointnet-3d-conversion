import torch
import torch.optim as optim
from tqdm import tqdm
import matplotlib.pyplot as plt
from .utils import ChamferDistance, plot_two_pc

def eval_ae(enc, dec, test_loader, device):
    enc, dec = enc.eval(), dec.eval()
    loss_func = ChamferDistance()

    loss = 0
    n_pc = 0

    with torch.no_grad():
        for (x_tr, y_tr) in test_loader:
            x_input = torch.FloatTensor(x_tr).to(device)
            out = dec(enc(x_input)[0])

            loss += loss_func(out, x_input).sum().item()
            n_pc += y_tr.shape[0]

    cd = float(loss) / n_pc
    print('Test CD: %.4f' % cd)
    return cd

def train_ae(enc, dec, n_epochs, train_loader, test_loader, device, lr=1e-4):
    loss_func = ChamferDistance()
    minimizer = optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=lr)

    losses = []

    for epoch_i in range(n_epochs):
        print('EPOCH %s' % epoch_i)
        eval_ae(enc, dec, test_loader, device)
        enc, dec = enc.train(), dec.train()

        for (x_tr, y_tr) in tqdm(train_loader):
            x_input = torch.FloatTensor(x_tr).to(device)
            out = dec(enc(x_input)[0])

            loss = loss_func(x_input, out).mean()

            minimizer.zero_grad()
            loss.backward()
            minimizer.step()

            losses.append(loss.item())

        plt.figure()
        plt.title('AE Loss')
        plt.plot(losses)
        plt.show()

    return enc, dec, losses
