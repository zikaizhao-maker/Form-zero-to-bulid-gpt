# 从零构建小型 GPT

实现包含词嵌入、可学习绝对位置嵌入、因果多头自注意力、前馈网络和自回归生成。模型从随机权重开始，在 Tiny Shakespeare 上预训练，再微调到英文记录字段抽取任务。

## 运行环境

正式实验使用 Python 3.13.5、PyTorch 2.9.1+cpu 和 AMD Ryzen 9 7940HX。程序也支持 CUDA 环境。Windows PowerShell 下在此目录运行以下命令。

```powershell
python -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cpu
& $py -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```


## 复现实验

```powershell
& $py data.py
& $py train.py pretrain --device cpu --threads 8 --output reproduction
& $py train.py sft --device cpu --threads 8 --output reproduction
& $py train.py scratch --device cpu --threads 8 --output reproduction
& $py train.py evaluate --device cpu --threads 2 --output reproduction
```

已有数据副本时，`data.py` 校验文本并重新生成监督数据。缺少原始文本时，程序从 [Tiny Shakespeare 下载地址](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt) 获取并校验 SHA-256。监督训练程序直接调用同一个确定性生成器，JSONL 用于人工检查。

安装 CUDA 版 PyTorch 后，可将 `--device cpu` 改为 `--device cuda` 使用 GPU。可用 `--steps 2 --eval-every 2 --batch-size 8 --output smoke` 对前三个阶段做快速连通性检查，然后指向同一目录运行 `evaluate`。完整实验和快测的分数对应各自训练预算。默认种子为 2026，设备和 PyTorch 构建可能影响数值结果。

## 本地推理

```powershell
& $py infer.py complete "KING RICHARD III:" --seed 2026
& $py infer.py extract --city oslo --fruit pear --color white --field fruit
& $py infer.py extract --city oslo --fruit pear --color white --field color
& $py infer.py --checkpoint reproduction/sft.pt extract --city oslo --fruit pear --color white --field fruit
```

默认从 `results/` 加载已训练权重并在 CPU 运行。字段抽取命令仅格式化输入，交给模型逐 token 生成。字段名、候选值和模板见 `data.py`。第三种模板可用 `--style unseen` 复现分布外检验。

## 源码与实验产物

| 文件 | 内容 |
| --- | --- |
| `model.py` | UTF-8 字节分词、GPT 解码器、权重加载及生成 |
| `data.py` | 预训练文本校验、监督样本生成、目标掩码与补齐 |
| `train.py` | 两阶段训练、随机初始化对照、留出评测 |
| `infer.py` | 本地 CPU/GPU 命令行推理 |
| `results/*.pt` | 依据验证损失保存的三个权重 |
| `results/*_history.json` | 训练参数、计时及损失记录 |
| `results/evaluation.json` | 困惑度、逐字段准确率和续写样例 |
| `results/predictions.jsonl` | 每条测试提示的原始输出、EOS 与计分 |
| `results/verification.txt` | 权重加载、掩码、数据划分和逐条结果复核 |

