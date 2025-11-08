import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import time
import math
from torch.utils.data import Dataset, DataLoader
import os
from pylab import mpl
mpl.rcParams["font.sans-serif"] = ["SimHei"]

# 设置随机种子
torch.manual_seed(42)
np.random.seed(42)

# 设备配置
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")


# 1. 数据预处理
class WikiTextDataset(Dataset):
    def __init__(self, file_path, seq_length=128):
        self.seq_length = seq_length
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()

        # 简单的文本预处理
        words = text.lower().split()

        # 构建词汇表
        self.vocab = {'<pad>': 0, '<unk>': 1}
        for word in words:
            if word not in self.vocab:
                self.vocab[word] = len(self.vocab)

        self.idx2word = {idx: word for word, idx in self.vocab.items()}
        self.vocab_size = len(self.vocab)

        # 将文本转换为索引
        self.data = [self.vocab.get(word, 1) for word in words]

        print(f"词汇表大小: {self.vocab_size}")
        print(f"数据长度: {len(self.data)}")

    def __len__(self):
        return len(self.data) // self.seq_length

    def __getitem__(self, idx):
        start_idx = idx * self.seq_length
        end_idx = start_idx + self.seq_length

        # 输入序列和目标序列（向右移动一位）
        input_seq = self.data[start_idx:end_idx]
        target_seq = self.data[start_idx + 1:end_idx + 1] if end_idx + 1 < len(self.data) else self.data[
                                                                                               start_idx + 1:] + [0]

        # 填充目标序列
        if len(target_seq) < self.seq_length:
            target_seq += [0] * (self.seq_length - len(target_seq))

        return torch.tensor(input_seq, dtype=torch.long), torch.tensor(target_seq, dtype=torch.long)


# 2. 位置编码
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)

        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:x.size(0), :]


# 3. Multi-Head Self-Attention
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super(MultiHeadAttention, self).__init__()
        assert d_model % num_heads == 0

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.d_k)

    def forward(self, q, k, v, mask=None):
        batch_size, seq_len = q.size(0), q.size(1)

        # 线性变换并分头
        q = self.w_q(q).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        k = self.w_k(k).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        v = self.w_v(v).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)

        # 计算注意力分数
        scores = torch.matmul(q, k.transpose(-2, -1)) / self.scale

        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        # Softmax和dropout
        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # 应用注意力权重
        attn_output = torch.matmul(attn_weights, v)

        # 合并多头
        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, seq_len, self.d_model
        )

        # 输出线性变换
        output = self.w_o(attn_output)

        return output, attn_weights


# 4. Position-wise Feed Forward Network
class PositionWiseFFN(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super(PositionWiseFFN, self).__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()

    def forward(self, x):
        return self.linear2(self.dropout(self.activation(self.linear1(x))))


# 5. Transformer编码器层
class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super(TransformerEncoderLayer, self).__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ffn = PositionWiseFFN(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # 自注意力 + 残差连接 + LayerNorm
        attn_output, attn_weights = self.self_attn(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_output))

        # FFN + 残差连接 + LayerNorm
        ffn_output = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_output))

        return x, attn_weights


# 6. 完整的Transformer模型
class TransformerLM(nn.Module):
    def __init__(self, vocab_size, d_model=512, num_layers=6, num_heads=8,
                 d_ff=2048, max_seq_length=128, dropout=0.1):
        super(TransformerLM, self).__init__()

        self.d_model = d_model
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_seq_length)
        self.dropout = nn.Dropout(dropout)

        self.layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])

        self.output_layer = nn.Linear(d_model, vocab_size)

        # 权重初始化
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)

    def forward(self, x, mask=None):
        # 嵌入层
        x = self.token_embedding(x) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)
        x = self.dropout(x)

        attn_weights_list = []
        for layer in self.layers:
            x, attn_weights = layer(x, mask)
            attn_weights_list.append(attn_weights)

        # 输出层
        logits = self.output_layer(x)

        return logits, attn_weights_list


# 7. 训练函数
def train_model(model, train_loader, val_loader, num_epochs=10, lr=0.001):
    model.to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=0)  # 忽略padding
    optimizer = optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.98), eps=1e-9)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.8)

    train_losses = []
    val_losses = []

    print("开始训练...")
    for epoch in range(num_epochs):
        # 训练阶段
        model.train()
        train_loss = 0
        start_time = time.time()

        for batch_idx, (data, targets) in enumerate(train_loader):
            data, targets = data.to(device), targets.to(device)

            optimizer.zero_grad()
            logits, _ = model(data)

            # 重塑用于计算损失
            logits = logits.view(-1, logits.size(-1))
            targets = targets.view(-1)

            loss = criterion(logits, targets)
            loss.backward()

            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss += loss.item()

            if batch_idx % 100 == 0:
                print(f'Epoch: {epoch + 1}, Batch: {batch_idx}, Loss: {loss.item():.4f}')

        scheduler.step()

        # 验证阶段
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for data, targets in val_loader:
                data, targets = data.to(device), targets.to(device)
                logits, _ = model(data)

                logits = logits.view(-1, logits.size(-1))
                targets = targets.view(-1)

                loss = criterion(logits, targets)
                val_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)

        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)

        epoch_time = time.time() - start_time
        print(f'Epoch: {epoch + 1}/{num_epochs}, Train Loss: {avg_train_loss:.4f}, '
              f'Val Loss: {avg_val_loss:.4f}, Time: {epoch_time:.2f}s')

    return train_losses, val_losses


# 8. 消融实验模型变体
class TransformerNoResidual(nn.Module):
    """无残差连接的Transformer"""

    def __init__(self, vocab_size, d_model=512, num_layers=6, num_heads=8, d_ff=2048):
        super(TransformerNoResidual, self).__init__()

        self.d_model = d_model
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model)
        self.dropout = nn.Dropout(0.1)

        self.attn_layers = nn.ModuleList([
            MultiHeadAttention(d_model, num_heads, 0.1) for _ in range(num_layers)
        ])
        self.ffn_layers = nn.ModuleList([
            PositionWiseFFN(d_model, d_ff, 0.1) for _ in range(num_layers)
        ])
        self.norms1 = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_layers)])
        self.norms2 = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_layers)])

        self.output_layer = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        x = self.token_embedding(x) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)
        x = self.dropout(x)

        # 无残差连接
        for attn, ffn, norm1, norm2 in zip(self.attn_layers, self.ffn_layers, self.norms1, self.norms2):
            attn_output, _ = attn(x, x, x)
            x = norm1(attn_output)  # 没有残差连接
            ffn_output = ffn(x)
            x = norm2(ffn_output)  # 没有残差连接

        return self.output_layer(x), None


class TransformerNoPE(nn.Module):
    """无位置编码的Transformer"""

    def __init__(self, vocab_size, d_model=512, num_layers=6, num_heads=8, d_ff=2048):
        super(TransformerNoPE, self).__init__()

        self.d_model = d_model
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.dropout = nn.Dropout(0.1)

        self.layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, num_heads, d_ff, 0.1)
            for _ in range(num_layers)
        ])

        self.output_layer = nn.Linear(d_model, vocab_size)

    def forward(self, x, mask=None):
        x = self.token_embedding(x) * math.sqrt(self.d_model)
        x = self.dropout(x)  # 没有位置编码

        for layer in self.layers:
            x, _ = layer(x, mask)

        return self.output_layer(x), None


class TransformerSingleHead(nn.Module):
    """单头注意力"""

    def __init__(self, vocab_size, d_model=512, num_layers=6, d_ff=2048):
        super(TransformerSingleHead, self).__init__()

        self.d_model = d_model
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model)
        self.dropout = nn.Dropout(0.1)

        self.layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, 1, d_ff, 0.1)  # 单头注意力
            for _ in range(num_layers)
        ])

        self.output_layer = nn.Linear(d_model, vocab_size)

    def forward(self, x, mask=None):
        x = self.token_embedding(x) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)
        x = self.dropout(x)

        for layer in self.layers:
            x, _ = layer(x, mask)

        return self.output_layer(x), None


# 主函数
def main():
    # 数据路径
    data_path = "D:\\Code\\pytorchCode\\data\\wikitext-2"
    train_file = os.path.join(data_path, "wiki.train.tokens")
    val_file = os.path.join(data_path, "wiki.valid.tokens")

    # 超参数
    batch_size = 32
    seq_length = 128
    d_model = 256
    num_layers = 4
    num_heads = 8
    d_ff = 1024
    num_epochs = 8
    lr = 0.001

    # 加载数据
    print("加载数据...")
    train_dataset = WikiTextDataset(train_file, seq_length)
    val_dataset = WikiTextDataset(val_file, seq_length)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    vocab_size = train_dataset.vocab_size

    # 完整模型
    print("训练完整Transformer模型...")
    full_model = TransformerLM(
        vocab_size=vocab_size,
        d_model=d_model,
        num_layers=num_layers,
        num_heads=num_heads,
        d_ff=d_ff,
        max_seq_length=seq_length
    )

    full_train_loss, full_val_loss = train_model(
        full_model, train_loader, val_loader, num_epochs, lr
    )

    # 消融实验
    models = {
        '完整模型': full_model,
        '无残差连接': TransformerNoResidual(vocab_size, d_model, num_layers, num_heads, d_ff),
        '无位置编码': TransformerNoPE(vocab_size, d_model, num_layers, num_heads, d_ff),
        '单头注意力': TransformerSingleHead(vocab_size, d_model, num_layers, d_ff)
    }

    results = {
        '完整模型': (full_train_loss, full_val_loss)
    }

    print("\n开始消融实验...")
    for name, model in models.items():
        if name != '完整模型':
            print(f"\n训练{name}...")
            train_loss, val_loss = train_model(model, train_loader, val_loader, num_epochs, lr)
            results[name] = (train_loss, val_loss)

    # 绘制loss曲线
    plt.figure(figsize=(5, 5))

    # 训练loss曲线
    for name, (train_loss, _) in results.items():
        plt.plot(train_loss, label=name, linewidth=2)

    plt.xlabel('Epoch')
    plt.ylabel('Training Loss')
    plt.title('训练Loss曲线')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('transformer_ablation_results.png', dpi=300, bbox_inches='tight')
    plt.show()

    # 最终性能对比
    print("\n最终性能对比:")
    print("-" * 50)
    for name, (train_loss, val_loss) in results.items():
        print(f"{name:15} | 最终训练Loss: {train_loss[-1]:.4f} | 最终验证Loss: {val_loss[-1]:.4f}")

    # 保存模型
    torch.save(full_model.state_dict(), 'transformer_lm_full.pth')
    print("\n完整模型已保存为 'transformer_lm_full.pth'")


if __name__ == "__main__":
    main()