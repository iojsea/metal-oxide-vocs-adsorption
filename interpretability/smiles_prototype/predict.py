#!/usr/bin/env python
# coding: utf-8

from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

import os.path as osp
import numpy as np
import pandas as pd

import torch
from descriptor import smiles2vec
from net import GCNNet

root = osp.abspath(osp.dirname(__file__))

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

def predict(smiles_list, model_file=None, device="cpu"):
    """
    批量预测吸附能
    :param smiles_list: SMILES字符串列表
    :param model_file: 模型文件路径
    :param device: 设备（cpu或cuda）
    :return: 预测结果列表
    """
    if model_file is None:
        # 寻找最新的模型
        model_files = [f for f in os.listdir("models") if f.startswith("weight_") and f.endswith(".pth")]
        if not model_files:
            raise ValueError("未找到预训练模型")
        # 按轮次排序
        model_files.sort(key=lambda x: int(x.split("_")[1].split(".")[0]), reverse=True)
        model_file = osp.join("models", model_files[0])
    
    model = load_model(model_file, device)
    results = []
    for smiles in smiles_list:
        try:
            energy = predict_adsorption_energy(smiles, model, device)
            results.append({"SMILES": smiles, "AdsorptionEnergy (eV)": energy})
        except Exception as e:
            print(f"处理SMILES {smiles}时出错: {e}")
            results.append({"SMILES": smiles, "AdsorptionEnergy (eV)": None})
    return results

if __name__ == "__main__":
    # 示例预测
    test_smiles = ["CC1=CC(=CC(=C1)C(C)(C)C)C", "CCCCOCCOCC(C)O"]
    results = predict(test_smiles)
    for result in results:
        print(f"SMILES: {result['SMILES']}")
        print(f"预测吸附能: {result['AdsorptionEnergy (eV)']:.6f} eV")
        print("-" * 50)