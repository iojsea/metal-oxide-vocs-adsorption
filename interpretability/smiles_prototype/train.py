import numpy as np
import os
import os.path as osp
import pickle
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score

import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.data import DataLoader

from descriptor import smiles2vec
from net import GCNNet

batch_size = 64  # 批大小
epochs = 200  # 训练轮次

device = 'cpu'  # 强制使用CPU训练
model = GCNNet().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)  # 初始学习率
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min',
                                                       factor=0.5, patience=5,  # 学习率衰减策略
                                                       min_lr=0.00001)

def load_data(file_name):
    """
    加载数据集
    :param file_name: 数据集文件路径
    :return: 数据集
    """
    df = pd.read_csv(file_name)
    datasets = []
    for _, row in df.iterrows():
        smiles = row['SMILES']
        adsorption_energy = row['AdsorptionEnergy (eV)']
        try:
            data = smiles2vec(smiles, evaluation=False, adsorption_energy=adsorption_energy)
            datasets.append(data)
        except Exception as e:
            print(f"处理SMILES {smiles}时出错: {e}")
    return datasets

def prepare_dataset():
    """
    准备训练集和验证集
    :return: 训练集加载器和验证集加载器
    """
    dataset = load_data("E:\桌面dsorption_energy_prediction_project\metal_oxides\Al2O3 (1 1 0)\batch_prediction_results_Al2O3_(110).csv")
    # 划分训练集和验证集（9:1）
    train_size = int(0.9 * len(dataset))
    valid_size = len(dataset) - train_size
    train_dataset, valid_dataset = torch.utils.data.random_split(dataset, [train_size, valid_size])
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size)
    return train_loader, valid_loader

def train(epoch, train_loader):
    """
    训练模型
    :param epoch: 训练轮次
    :param train_loader: 训练集加载器
    :return: 训练损失
    """
    model.train()
    loss_all = 0

    for data in train_loader:
        data = data.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = F.mse_loss(output, data.adsorption_energy)
        loss.backward()
        loss_all += loss.item() * data.num_graphs
        optimizer.step()
    return loss_all / len(train_loader.dataset)

def test(loader, collect_predictions=False):
    model.eval()
    mse = 0
    mae = 0
    predictions = []
    actuals = []
    
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            output = model(data)
            
            mse += F.mse_loss(output, data.adsorption_energy).item() * data.num_graphs
            mae += F.l1_loss(output, data.adsorption_energy).item() * data.num_graphs
            
            if collect_predictions:
                predictions.extend(output.detach().cpu().numpy().flatten())
                actuals.extend(data.adsorption_energy.detach().cpu().numpy().flatten())
    
    if collect_predictions:
        return mse / len(loader.dataset), mae / len(loader.dataset), predictions, actuals
    else:
        return mse / len(loader.dataset), mae / len(loader.dataset)

def plot_predictions(train_actuals, train_predictions, test_actuals, test_predictions, save_path="predictions_plot.png"):
    """
    绘制实际值vs预测值的散点图，区分训练集和测试集
    :param train_actuals: 训练集实际值
    :param train_predictions: 训练集预测值
    :param test_actuals: 测试集实际值
    :param test_predictions: 测试集预测值
    :param save_path: 图像保存路径
    """
    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
    plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号
    
    plt.figure(figsize=(10, 8))
    
    # 绘制训练集散点图（蓝色）
    plt.scatter(train_actuals, train_predictions, alpha=0.6, edgecolors='k', s=50, color='blue', label='训练集')
    
    # 绘制测试集散点图（红色）
    plt.scatter(test_actuals, test_predictions, alpha=0.6, edgecolors='k', s=50, color='red', label='测试集')
    
    # 绘制对角线（理想情况）
    all_actuals = train_actuals + test_actuals
    all_predictions = train_predictions + test_predictions
    min_val = min(min(all_actuals), min(all_predictions))
    max_val = max(max(all_actuals), max(all_predictions))
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
    
    # 计算R²分数
    train_r2 = r2_score(train_actuals, train_predictions)
    test_r2 = r2_score(test_actuals, test_predictions)
    
    # 设置图表标题和标签
    plt.title(f'实际吸附能 vs 预测吸附能 (训练集$R^2$ = {train_r2:.4f}, 测试集$R^2$ = {test_r2:.4f})', fontsize=16)
    plt.xlabel('实际吸附能 (eV)', fontsize=14)
    plt.ylabel('预测吸附能 (eV)', fontsize=14)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tick_params(axis='both', labelsize=12)
    plt.legend(fontsize=12)
    
    # 保存图像
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"预测性能图已保存到: {save_path}")

def plot_training_history(hist, save_path="training_history.png"):
    """
    绘制训练历史图，包括loss、MSE和MAE的变化
    :param hist: 训练历史数据
    :param save_path: 图像保存路径
    """
    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
    plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号
    
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 15))
    
    # 绘制loss变化
    ax1.plot(hist["loss"], label='Training Loss', color='blue', linewidth=2)
    ax1.set_title('Training Loss变化', fontsize=14)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.grid(True, linestyle='--', alpha=0.7)
    ax1.legend()
    
    # 绘制MSE变化
    ax2.plot(hist["mse"], label='Validation MSE', color='red', linewidth=2)
    ax2.set_title('Validation MSE变化', fontsize=14)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('MSE', fontsize=12)
    ax2.grid(True, linestyle='--', alpha=0.7)
    ax2.legend()
    
    # 绘制MAE变化
    ax3.plot(hist["mae"], label='Validation MAE', color='green', linewidth=2)
    ax3.set_title('Validation MAE变化', fontsize=14)
    ax3.set_xlabel('Epoch', fontsize=12)
    ax3.set_ylabel('MAE', fontsize=12)
    ax3.grid(True, linestyle='--', alpha=0.7)
    ax3.legend()
    
    # 调整布局
    plt.tight_layout()
    
    # 保存图像
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"训练历史图已保存到: {save_path}")

def main():
    """
    主函数
    """
    train_loader, valid_loader = prepare_dataset()

    hist = {"loss":[], "mse":[], "mae":[]}
    best_mse = float('inf')
    for epoch in range(1, epochs+1):
        train_loss = train(epoch, train_loader)
        mse, mae = test(valid_loader)

        hist["loss"].append(train_loss)
        hist["mse"].append(mse)
        hist["mae"].append(mae)
        
        # 保存每个epoch的模型
        epoch_path = "models/weight_{}.pth".format(epoch)
        torch.save(model.state_dict(), epoch_path)
        
        # 保存最好的模型
        if mse <= best_mse:
            best_mse = mse
            best_path = "models/best_model.pth"
            torch.save(model.state_dict(), best_path)
            print(f'Epoch: {epoch}, Train loss: {train_loss:.3f}, Test_mse: {mse:.3f}, Test_mae: {mae:.3f} - 新的最佳模型')
        else:
            print(f'Epoch: {epoch}, Train loss: {train_loss:.3f}, Test_mse: {mse:.3f}, Test_mae: {mae:.3f}')
    
    # 训练结束后，使用最佳模型生成预测性能图
    print("\n训练完成，生成预测性能图...")
    model.load_state_dict(torch.load("models/best_model.pth"))
    
    # 分别获取训练集和测试集的预测结果
    train_mse, train_mae, train_predictions, train_actuals = test(train_loader, collect_predictions=True)
    test_mse, test_mae, test_predictions, test_actuals = test(valid_loader, collect_predictions=True)
    
    # 生成彩色散点图
    plot_predictions(train_actuals, train_predictions, test_actuals, test_predictions)
    
    # 生成训练历史图
    print("\n生成训练历史图...")
    plot_training_history(hist)

if __name__ == "__main__":
    # 创建models目录
    if not osp.exists("models"):
        os.makedirs("models")
    main()