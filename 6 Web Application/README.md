# 吸附能预测 Web 应用

在项目根目录运行：

```powershell
conda activate vocs_adsorption
python "6 Web Application/app.py"
```

打开 http://127.0.0.1:5000/ 。服务仅监听本机，优先使用 CUDA，没有可用 GPU 时使用 CPU。在启动终端按 Ctrl+C 停止服务。

## 单次预测

1. 上传晶体文件，例如 `3 Prediction and Screening/Data/metal_oxide/TiO2_anatase (1 0 1).cif`。
2. 上传分子文件，例如 `3 Prediction and Screening/Data/vocs/1.cif`。
3. 按晶面填写 Miller 指数。本例为 `1, 0, 1`，三个整数不能全为零。
4. 提交后查看吸附能。本例约为 `-0.5624 eV`，为模型预测值，不是实验测量值或 DFT 计算值。页面的附加估算不属于模型直接输出。

## 模型与接口

应用调用 `3 Prediction and Screening/predict.py`，直接加载 Exp07 第 154 轮权重：

`2 Transfer Learning/Results/20261225_203548_088977/exp07_ads0929_freezemol_from_exp06/best_model.pt`

- `GET /health`：查看模型名称、轮次、加载状态和计算设备。
- `POST /predict`：使用 `multipart/form-data` 提交 `crystal_cif`、`molecule_cif` 和 `miller_h`、`miller_k`、`miller_l`。整个请求不得超过 16 MiB。返回的 `adsorption_energy` 单位为 eV。
