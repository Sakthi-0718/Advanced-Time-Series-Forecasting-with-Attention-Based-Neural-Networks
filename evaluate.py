import argparse, torch
from data import get_dataloaders
from models import AttnSeq2Seq, BaselineLSTM
import math, numpy as np

def load_model(path, model):
    d = torch.load(path, map_location='cpu')
    model.load_state_dict(d['model_state'])
    return model

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--model', choices=['attention','baseline'], default='attention')
    parser.add_argument('--input_window', type=int, default=60)
    parser.add_argument('--output_window', type=int, default=10)
    args = parser.parse_args()

    train_loader, val_loader, test_loader, scaler = get_dataloaders(args.input_window, args.output_window, batch_size=64)
    if args.model == 'attention':
        model = AttnSeq2Seq(input_size=3, hidden_size=64, output_size=1, device='cpu')
    else:
        model = BaselineLSTM(input_size=3, hidden_size=64, output_size=1)
    model = load_model(args.checkpoint, model)
    model.eval()
    import torch
    total_mae = total_rmse = 0.0
    count = 0
    with torch.no_grad():
        for x,y in test_loader:
            out, attn = (model(x, y.size(1), teacher_forcing_ratio=0.0) if args.model=='attention' else (model(x, y.size(1)), None))
            if isinstance(out, tuple):
                out = out[0]
            out = out.squeeze(-1)
            total_mae += torch.sum(torch.abs(out-y)).item()
            total_rmse += torch.sum((out-y)**2).item()
            count += x.size(0)
    mae = total_mae / (count * y.size(1))
    rmse = math.sqrt(total_rmse / (count * y.size(1)))
    print(f'Test MAE: {mae:.6f}, RMSE: {rmse:.6f}')
    # simple attention dump for first batch
    if attn is not None:
        print('Attention shape (batch, out_len, seq_len):', attn.shape)
        import numpy as np
        np.set_printoptions(precision=3, suppress=True)
        print(attn[0].numpy())

if __name__ == '__main__':
    main()
