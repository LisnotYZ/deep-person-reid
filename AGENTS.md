# Repository Guidelines

## 项目结构

`torchreid/` 是行人重识别核心库。数据集和预处理放在 `data/`，网络结构放在 `models/`，训练与评估流程放在 `engine/`，损失函数和检索指标分别放在 `losses/` 和 `metrics/`。

`scripts/main.py` 是训练和评估入口。通用默认值定义在 `scripts/default_config.py`，单次实验优先使用 `configs/` 下的 YAML 或命令行覆盖参数。独立研究项目放在 `projects/`，辅助脚本放在 `tools/`，文档放在 `docs/`。

## 开发环境与运行

开发环境位于 Linux 主机上。通过 SSH 登录后，进入与 Windows 路径 `X:\reid\deep-person-reid` 对应的工程目录。

```bash
ssh xie@10.1.1.10
cd /media/xie/5b358c73-a12c-4eed-8230-44dc0e6f4b71/home/reid/deep-person-reid
```

以下命令均在 Linux 主机的仓库根目录执行。先安装与本机环境匹配的 PyTorch 和 torchvision。

- `pip install -r requirements.txt` 安装其余依赖。
- `python setup.py develop` 以开发模式安装包并构建 Cython 扩展。
- `make build-image` 构建可选的 Docker 镜像 `deeppreid:v0`。

以下 Bash 示例使用 Market1501 训练 OSNet。将 `DATA` 改为本地数据集根目录。

```bash
DATA=/path/to/reid-data
CFG=configs/im_osnet_x1_0_softmax_256x128_amsgrad_cosine.yaml
python scripts/main.py --config-file "$CFG" --root "$DATA" --transforms random_flip random_erase
```

实验日志和权重写入 `data.save_dir`。比较不同实验时，为每次运行指定独立目录。不要提交数据集、权重或训练日志。

## 代码风格与命名

Python 使用 4 个空格缩进，建议每行不超过 79 个字符。函数和变量使用 `snake_case`，类使用 `PascalCase`。实验配置名沿用模型、损失、输入尺寸和优化器的顺序，例如 `im_osnet_x1_0_softmax_256x128_amsgrad.yaml`。

`bash linter.sh` 依次运行 isort、YAPF 和 Flake8。前两步会直接改写文件，提交前请检查 `git diff`。仅检查风格可运行 `flake8 .`。

## 测试与评估

仓库未指定统一测试框架或覆盖率门槛。新增回归测试建议命名为 `test_<模块>.py`，固定随机种子并说明预期结果。修改排序指标时，可运行 `python torchreid/metrics/rank_cylib/test_cython.py` 比较 Python 和 Cython 耗时，另用固定输入核对结果一致性。

复用上面的变量，将 `CKPT` 设为实际权重路径后执行评估。

```bash
python scripts/main.py --config-file "$CFG" --root "$DATA" model.load_weights "$CKPT" test.evaluate True
```

## 提交与合并请求

历史提交常用简短英文摘要，如 `add docker support`。每次提交聚焦一项改动。合并请求请说明动机、影响范围、关联问题和验证命令。涉及模型效果时，附上数据集、配置、权重来源以及改动前后的 Rank-1 和 mAP，并注明未验证项。
