import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import matplotlib.pyplot as plt

def eval_net(net, test_loader, device):
    net = net.eval()

    acc = 0
    n_pc = 0

    with torch.no_grad():
        for (x_tr, y_tr) in test_loader:
            x_input = torch.FloatTensor(x_tr).to(device)
            y_input = torch.LongTensor(y_tr).to(device)

            probs = net(x_input)
            acc += (probs.data.cpu().argmax(dim=1) == y_tr).sum()
            n_pc += y_tr.shape[0]

    acc = float(acc.data.cpu().numpy()) / n_pc
    print('Test accuracy: %.2f' % acc)
    return acc

def train_net(net, n_epochs, train_loader, test_loader, device, lr=1e-4):
    loss_func = nn.CrossEntropyLoss()
    minimizer = optim.Adam(net.parameters(), lr=lr)

    losses = []

    for epoch_i in range(n_epochs):
        print('EPOCH %s' % epoch_i)
        eval_net(net, test_loader, device)
        net = net.train()

        for (x_tr, y_tr) in tqdm(train_loader):
            x_input = torch.FloatTensor(x_tr).to(device)
            y_input = torch.LongTensor(y_tr).to(device)

            probs = net(x_input)

            loss = loss_func(probs, y_input).mean()
            minimizer.zero_grad()
            loss.backward()
            minimizer.step()

            losses.append(loss.item())

        plt.figure()
        plt.title('Loss')
        plt.plot(losses)
        plt.show()

    return net, losses
