# 手写数字识别示例

这是一个使用 PyTorch 实现的手写数字识别项目，基于 MNIST 数据集。项目涵盖了模型的训练、保存、加载以及部署到 Hugging Face Hub 的完整流程。

## 项目结构


## 环境设置

1.  **安装 `uv` 包管理器** (推荐):

    ```bash
    pip install uv
    ```

2.  **安装项目依赖**:

    ```bash
    uv sync
    ```

    或者，如果您使用 `pip`:

    ```bash
    pip install torch torchvision huggingface_hub safetensors matplotlib
    ```

## 脚本功能与使用

### 1. 模型训练与保存 (`model_create.py`)

该脚本定义了一个简单的神经网络 `SimpleNet`，用于训练 MNIST 数据集，并将训练好的模型权重保存为 `.bin` 和 `.safetensors` 格式。

-   **功能**: 定义模型、加载 MNIST 数据集、训练模型、保存模型权重。
-   **运行方式**:

    ```bash
    python model_create.py
    ```

    运行后，会在 `model/` 目录下生成 `simple.bin` 和 `simple.safetensors` 文件，并显示随机预测结果。

-   **关键点**:
    -   `SimpleNet` 继承自 `nn.Module`，包含三个全连接层。
    -   使用 `nn.CrossEntropyLoss` 作为损失函数，`optim.SGD` 作为优化器。
    -   模型训练过程中，输入图像会通过 `transforms.Compose` 进行 `ToTensor()` 和 `Normalize()` 处理，确保数据标准化。
    -   模型权重同时保存为 `simple.bin` (PyTorch 默认序列化) 和 `simple.safetensors` (更安全、高效的格式)。

### 2. 模型上传到 Hugging Face Hub (`model_upload.py`)

该脚本演示如何将本地训练好的模型文件 (`simple.safetensors`) 上传到 Hugging Face Hub。

-   **功能**: 使用 `huggingface_hub` 库将模型文件上传到指定仓库。
-   **运行方式**:

    在运行此脚本前，请确保您已登录 Hugging Face Hub (通过 `huggingface-cli login` 或设置 `HF_TOKEN` 环境变量)。

    ```bash
    python model_upload.py
    ```

-   **关键点**:
    -   需要 Hugging Face 认证令牌。
    -   `HfApi().upload_file()` 用于上传文件，指定本地路径、仓库内路径、仓库 ID 和仓库类型。
    -   推荐上传 `.safetensors` 格式，因为它更安全且加载速度更快。

### 3. 模型加载与使用 (`model_use.py`)

该脚本演示如何从本地加载模型权重，并使用模型进行预测。它也包含了从 Hugging Face Hub 下载模型并加载的示例代码。

-   **功能**: 从本地或 Hugging Face Hub 加载模型、进行预测、显示预测结果。
-   **运行方式**:

    ```bash
    python model_use.py
    ```

-   **关键点**:
    -   **本地加载**: `model.load_state_dict(safetensors.torch.load_file('simple.safetensors'))` 直接从本地文件加载权重。
    -   **从 Hugging Face Hub 下载并加载** (示例代码，默认未启用):
        ```python
        # from huggingface_hub import hf_hub_download
        # model_path = hf_hub_download(repo_id="WeiJay/simple", filename="simple.safetensors", repo_type="model")
        # model.load_state_dict(safetensors.torch.load_file(model_path))
        ```
    -   **数据预处理一致性**: 在 `model_use.py` 中，为了确保模型推理的准确性，对 `testset` 的 `transform` 参数进行了修改，使其与 `model_create.py` 中的训练预处理保持一致（包含 `Normalize`）。为了正确显示图像，`show_random_predictions` 函数中添加了反标准化操作。

## 关于 `.bin` 和 `.safetensors` 格式

-   **`.bin` (PyTorch 默认)**:
    -   本质上是使用 Python 的 `pickle` 模块序列化 PyTorch 模型的 `state_dict`。
    -   **优点**: 使用简单，是 PyTorch 的原生方式。
    -   **缺点**: 存在安全隐患（`pickle` 可以执行任意代码），加载速度可能较慢，内存效率不高。

-   **`.safetensors` (Hugging Face 推荐)**:
    -   一种更安全、更快、内存效率更高的张量存储格式，不使用 `pickle`。
    -   **优点**: 消除了 `pickle` 的安全风险，加载速度更快，内存占用更低，理论上可跨框架使用。
    -   **缺点**: 需要安装 `safetensors` 库。

**重要提示**: 两种格式不能通过简单修改文件扩展名来转换。需要使用各自库提供的函数进行保存和加载。

## 数据预处理一致性

在机器学习模型中，训练和推理时的数据预处理步骤必须保持完全一致。如果训练时对数据进行了标准化（如 `Normalize`），那么在推理时也必须进行相同的标准化操作。否则，模型将接收到分布不一致的数据，导致预测准确性下降。

本项目在 `model_use.py` 中已确保了这一点，并在可视化时通过反标准化来正确显示图像。
