#!/usr/bin/env python
# coding: utf-8

import pandas as pd
import torch
from descriptor import smiles2vec
from net import GCNNet

def load_model(model_file, device="cpu"):
    """
    加载预训练模型
    :param model_file: 模型文件路径
    :param device: 设备（cpu或cuda）
    :return: 加载的模型
    """
    model = GCNNet().to(device)
    model.load_state_dict(torch.load(model_file, map_location=device))
    model.eval()
    return model

def predict_adsorption_energy(smiles, model, device="cpu"):
    """
    预测吸附能
    :param smiles: SMILES字符串
    :param model: 预训练模型
    :param device: 设备（cpu或cuda）
    :return: 预测的吸附能
    """
    data = smiles2vec(smiles, evaluation=True)
    with torch.no_grad():
        data = data.to(device)
        adsorption_energy = model(data)
        adsorption_energy = adsorption_energy.cpu().numpy()
    return adsorption_energy[0][0]

if __name__ == "__main__":
    # 加载测试数据
    df = pd.read_csv("Data_Smiles_AdsorptionEnergy.csv")
    test_data = df.head(5)  # 取前5个样本进行测试
    
    # 加载最好的模型
    model = load_model("models/best_model.pth")
    
    print("模型测试结果：")
    print("-" * 80)
    print(f"{'SMILES':<60} {'实际吸附能 (eV)':<20} {'预测吸附能 (eV)':<20} {'误差'}")
    print("-" * 80)
    
    total_error = 0
    for _, row in test_data.iterrows():
        smiles = row['SMILES']
        actual_energy = row['AdsorptionEnergy (eV)']
        predicted_energy = predict_adsorption_energy(smiles, model)
        error = abs(predicted_energy - actual_energy)
        total_error += error
        
        print(f"{smiles[:57] + '...':<60} {actual_energy:<20.6f} {predicted_energy:<20.6f} {error:.6f}")
    
    print("-" * 80)
    print(f"平均绝对误差: {total_error / len(test_data):.6f} eV")