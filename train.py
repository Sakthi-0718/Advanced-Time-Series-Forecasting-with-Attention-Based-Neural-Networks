import argparse, os, math
import torch
import torch.nn as nn
from torch.optim import Adam
from tqdm import tqdm
from data import get_dataloaders
from models import AttnSeq2Seq, BaselineLSTM
import numpy as np

def mae(a,b): return torch.mean(torch.abs(a-b)).item()
def rmse(a,b): return torch.sqrt(torch.mean((a-b)**2)).item()
def directional_accuracy(preds, truths):
    # preds/truths: (batch, seq_len)
    p_dir = torch.sign(preds[:,1:] - preds[:,:-1])
    t_dir = torch.sign(truths[:,1:] - truths[:,:-1])
    return (p_dir == t_dir).float().mean().item()

def train(model, opt, criterion, loader, device):
    model.train()
    total_loss = 0.0
    for x,y in loader:
        x = x.to(device)
        y = y.to(device)
        opt.zero_grad()
        if isinstance(model, AttnSeq2Seq):
            out, _ = model(x, y.size(1), teacher_forcing_ratio=0.5, targets=y.unsqueeze(-1))
            out = out.squeeze(-1)
        else:
            out = model(x, y.size(1)).squeeze(-1)
        loss = criterion(out, y)
        loss.backward()
        opt.step()
        total_loss += loss.item()*x.size(0)
    return total_loss / len(loader.dataset)

def evaluate(model, loader, device):
    model.eval()
    import torch
    total_mae = total_rmse = total_da = 0.0
    count = 0
    with torch.no_grad():
        for x,y in loader:
            x = x.to(device)
            y = y.to(device)
            if isinstance(model, AttnSeq2Seq):
                out, attn = model(x, y.size(1), teacher_forcing_ratio=0.0)
                out = out.squeeze(-1)
            else:
                out = model(x, y.size(1)).squeeze(-1)
                attn = None
            total_mae += torch.sum(torch.abs(out-y)).item()
            total_rmse += torch.sum((out-y)**2).item()
            total_da += directional_accuracy(out, y) * x.size(0)
            count += x.size(0)
    mae_val = total_mae / (count * y.size(1))
    rmse_val = math.sqrt(total_rmse / (count * y.size(1)))
    da_val = total_da / count
    return mae_val, rmse_val, da_val, attn

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=['attention','baseline'], default='attention')
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--input_window', type=int, default=60)
    parser.add_argument('--output_window', type=int, default=10)
    parser.add_argument('--hidden', type=int, default=64)
    parser.add_argument('--save_dir', type=str, default='checkpoints')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_loader, val_loader, test_loader, scaler = get_dataloaders(args.input_window, args.output_window, args.batch_size)
    if args.model == 'attention':
        model = AttnSeq2Seq(input_size=3, hidden_size=args.hidden, output_size=1, device=device)
    else:
        model = BaselineLSTM(input_size=3, hidden_size=args.hidden, output_size=1)
    model = model.to(device)
    opt = Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    os.makedirs(args.save_dir, exist_ok=True)
    best_rmse = float('inf')
    for ep in range(1, args.epochs+1):
        loss = train(model, opt, criterion, train_loader, device)
        val_mae, val_rmse, val_da, _ = evaluate(model, val_loader, device)
        print(f'Epoch {ep}: train_loss={loss:.6f} val_mae={val_mae:.6f} val_rmse={val_rmse:.6f} val_da={val_da:.4f}')
        # save
        if val_rmse < best_rmse:
            best_rmse = val_rmse
            torch.save({'model_state': model.state_dict(), 'scaler': None}, os.path.join(args.save_dir, 'best.pth'))

    # final test evaluation
    test_mae, test_rmse, test_da, attn = evaluate(model, test_loader, device)
    print('Test -- MAE: {:.6f}, RMSE: {:.6f}, Directional Acc: {:.4f}'.format(test_mae, test_rmse, test_da))
    # save final
    torch.save({'model_state': model.state_dict()}, os.path.join(args.save_dir, 'final.pth'))

if __name__ == '__main__':
    main()
