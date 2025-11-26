import torch
import torch.nn as nn
import torch.nn.functional as F

class AdditiveAttention(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.w1 = nn.Linear(hidden_size, hidden_size, bias=False)
        self.w2 = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v = nn.Linear(hidden_size, 1, bias=False)
    def forward(self, enc_outputs, dec_hidden):
        # enc_outputs: (batch, seq_len, hidden)
        # dec_hidden: (batch, hidden)  -> expand to (batch, seq_len, hidden)
        score = self.v(torch.tanh(self.w1(enc_outputs) + self.w2(dec_hidden).unsqueeze(1)))  # (batch, seq_len, 1)
        attn_weights = torch.softmax(score, dim=1)  # (batch, seq_len, 1)
        context = (attn_weights * enc_outputs).sum(dim=1)  # (batch, hidden)
        return context, attn_weights.squeeze(-1)

class Encoder(nn.Module):
    def __init__(self, input_size, hidden_size, n_layers=1, dropout=0.1):
        super().__init__()
        self.rnn = nn.LSTM(input_size, hidden_size, batch_first=True, num_layers=n_layers, dropout=dropout)
    def forward(self, x):
        outputs, (h, c) = self.rnn(x)
        # outputs: (batch, seq_len, hidden)
        return outputs, (h, c)

class Decoder(nn.Module):
    def __init__(self, hidden_size, output_size, n_layers=1):
        super().__init__()
        self.rnn = nn.LSTM(hidden_size + output_size, hidden_size, batch_first=True, num_layers=n_layers)
        self.fc = nn.Linear(hidden_size, output_size)
    def forward(self, input_step, hidden, context):
        # input_step: (batch, 1, output_size) previous target (teacher forcing)
        # context: (batch, hidden)
        context = context.unsqueeze(1)
        rnn_input = torch.cat([input_step, context], dim=2)
        out, hidden = self.rnn(rnn_input, hidden)
        pred = self.fc(out.squeeze(1))
        return pred, hidden

class AttnSeq2Seq(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, device):
        super().__init__()
        self.device = device
        self.encoder = Encoder(input_size, hidden_size)
        self.attn = AdditiveAttention(hidden_size)
        self.decoder = Decoder(hidden_size, output_size)
        self.output_size = output_size
    def forward(self, src, target_len, teacher_forcing_ratio=0.5, targets=None):
        # src: (batch, seq_len, features)
        batch_size = src.size(0)
        enc_outputs, hidden = self.encoder(src)
        h, c = hidden
        dec_hidden = (h, c)
        # initial decoder input: last value of target series (use last input step's first feature)
        last = src[:, -1:, 0:1]  # (batch,1,1)
        outputs = []
        attn_weights_all = []
        prev = last
        for t in range(target_len):
            # compute context using hidden state h[-1]
            dec_h_for_attn = dec_hidden[0][-1]  # (batch, hidden)
            context, attn_weights = self.attn(enc_outputs, dec_h_for_attn)
            pred, dec_hidden = self.decoder(prev, dec_hidden, context)
            outputs.append(pred.unsqueeze(1))
            attn_weights_all.append(attn_weights.unsqueeze(1))
            if targets is not None and torch.rand(1).item() < teacher_forcing_ratio:
                prev = targets[:, t:t+1].unsqueeze(-1)  # (batch,1,1)
            else:
                prev = pred.unsqueeze(1)
        outputs = torch.cat(outputs, dim=1)  # (batch, target_len, output_size)
        attn_weights_all = torch.cat(attn_weights_all, dim=1)  # (batch, target_len, seq_len)
        return outputs, attn_weights_all

class BaselineLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, n_layers=1):
        super().__init__()
        self.rnn = nn.LSTM(input_size, hidden_size, batch_first=True, num_layers=n_layers)
        self.fc = nn.Linear(hidden_size, output_size)
    def forward(self, x, target_len):
        out, (h,c) = self.rnn(x)
        # take last hidden
        last = h[-1]
        # repeat and project
        preds = self.fc(last).unsqueeze(1).repeat(1, target_len, 1)
        return preds
