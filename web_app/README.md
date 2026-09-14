# 吸附能预测Web界面

这是一个基于Flask的Web应用，用于预测晶体-分子系统的吸附能。

## 功能特性

- 📤 支持上传晶体和分子的CIF文件
- 🔢 输入晶面的Miller指数（h, k, l）
- 🧪 实时预测吸附能
- 🎨 美观的用户界面
- 📱 响应式设计，支持移动端

## 系统要求

- Python 3.8+
- CUDA（可选，用于GPU加速）

## 安装步骤

1. 安装依赖：
```bash
cd web_app
pip install -r requirements.txt
```

2. 确保模型文件存在：
   - 模型路径：`../experiments/transfer_learning/exp07_ads0929_freezemol_from_exp06/transfer_learning_results/best_model.pt`
   - 如果模型文件不存在，请先运行迁移学习训练

## 使用方法

1. 启动Web服务：
```bash
python app.py
```

2. 打开浏览器访问：
   - 本地访问：http://localhost:5000
   - 局域网访问：http://[你的IP地址]:5000

3. 使用界面：
   - 上传晶体CIF文件
   - 上传分子CIF文件
   - 输入Miller指数（h, k, l）
   - 点击"开始预测"按钮
   - 查看预测结果

## API接口

### POST /predict

预测吸附能

**请求参数：**
- `crystal_cif`: 晶体CIF文件
- `molecule_cif`: 分子CIF文件
- `miller_h`: Miller指数h
- `miller_k`: Miller指数k
- `miller_l`: Miller指数l

**响应示例：**
```json
{
  "success": true,
  "adsorption_energy": 0.1234,
  "miller_indices": [0, 0, 1],
  "crystal_file": "crystal.cif",
  "molecule_file": "molecule.cif"
}
```

### GET /health

健康检查

**响应示例：**
```json
{
  "status": "ok",
  "model_loaded": true,
  "device": "cuda"
}
```

## 配置

可以在 `app.py` 中修改以下配置：

- `UPLOAD_FOLDER`: 上传文件临时存储目录（默认：`uploads`）
- `MAX_CONTENT_LENGTH`: 最大文件上传大小（默认：16MB）
- 模型路径：修改 `load_model()` 函数中的 `model_path`

## 注意事项

1. 确保上传的文件是有效的CIF格式
2. Miller指数必须是整数
3. 首次运行会自动创建上传目录
4. 预测完成后会自动删除临时文件

## 故障排除

### 模型加载失败

- 检查模型文件是否存在
- 检查模型文件路径是否正确
- 查看日志文件 `prediction_gui.log` 获取详细错误信息

### 文件上传失败

- 检查文件大小是否超过限制（16MB）
- 检查文件格式是否为CIF
- 检查上传目录是否有写入权限

### 预测失败

- 检查CIF文件格式是否正确
- 检查Miller指数是否为整数
- 查看日志文件获取详细错误信息

## 技术栈

- **后端**: Flask, PyTorch
- **前端**: HTML, CSS, JavaScript
- **深度学习**: PyTorch, CGCNN
- **文件处理**: pymatgen, ASE

## 许可证

本项目遵循MIT许可证。

## 联系方式

如有问题或建议，请联系项目维护者。
