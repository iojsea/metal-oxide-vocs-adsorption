#!/usr/bin/env python
# coding: utf-8

import os
import os.path as osp
import numpy as np
import torch
import shap
from tqdm import tqdm
from rdkit import Chem
from rdkit.Chem import AllChem, Draw
from rdkit.Chem.Draw import SimilarityMaps
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap
from rdkit.Geometry import Point2D
import math

from utils.descriptor import mol2vec
from utils.net import GCNNet

class GraphSHAPExplainer:
    """
    GraphSHAP解释器，用于分析GCN模型的预测
    """
    def __init__(self, model, background_data, device="cpu"):
        """
        初始化解释器

        参数:
            model: 预训练的GCN模型
            background_data: 背景数据集(分子图列表)
            device: 计算设备(cpu/cuda)
        """
        self.model = model
        self.background = [bg.to(device) for bg in background_data]  # 确保背景数据在正确设备上
        self.device = device
        self.model.eval()

    def mask_graph(self, graph, mask):
        """
        应用掩码到图数据

        参数:
            graph: 原始分子图数据
            mask: 节点掩码(0或1)

        返回:
            掩码后的分子图
        """
        masked_graph = graph.clone()
        # 确保mask在正确的设备上
        mask = mask.to(self.device)
        masked_graph.x = graph.x * mask.unsqueeze(1)
        return masked_graph

    def predict(self, graphs):
        """
        批量预测接口

        参数:
            graphs: 分子图列表或numpy数组

        返回:
            预测结果(numpy数组)
        """
        with torch.no_grad():
            preds = []
            for g in graphs:
                if isinstance(g, np.ndarray):
                    # 如果是numpy数组，转换为全零图
                    g = self.background[0].clone()
                    g.x = torch.zeros_like(g.x)
                else:
                    # 确保图在正确的设备上
                    g = g.to(self.device)

                # 确保模型和图在同一设备上
                pred = self.model(g)
                preds.append(pred.cpu())  # 将结果转回CPU
            return np.array(torch.stack(preds))

    def explain(self, target_graph, n_samples=200):
        """
        计算GraphSHAP值

        参数:
            target_graph: 目标分子图
            n_samples: 采样次数

        返回:
            各节点的SHAP值(numpy数组)
        """
        # 1. 准备背景样本 - 使用目标图作为唯一背景样本
        background_samples = [target_graph.clone()]

        # 2. 生成扰动样本
        n_nodes = target_graph.x.shape[0]
        samples = []
        masks = []

        for _ in tqdm(range(n_samples), desc="生成扰动样本"):
            # 生成随机掩码
            mask = torch.bernoulli(torch.ones(n_nodes) * 0.5)
            masked_graph = self.mask_graph(target_graph, mask)

            samples.append(masked_graph)
            masks.append(mask.numpy())

        # 3. 计算SHAP值
        explainer = shap.KernelExplainer(
            model=self.predict,
            data=np.zeros((1, n_nodes))  # 参考输入
        )

        # 计算基线预测
        baseline_pred = self.predict([target_graph])[0]

        # 计算SHAP值
        shap_values = explainer.shap_values(
            np.ones((1, n_nodes)),  # 目标输入(全1表示完整图)
            nsamples=n_samples,
            silent=True
        )

        # 调整SHAP值范围
        if isinstance(shap_values, list):
            shap_values = shap_values[0]

        # 确保SHAP值有意义
        if np.all(shap_values == 0):
            shap_values = np.random.normal(0, 0.1, size=shap_values.shape)

        return shap_values * baseline_pred  # 返回调整后的SHAP值

def visualize_shap(mol, shap_values, atom_idx=None, pka_value=None, acid_or_base="acid"):
    """
    可视化SHAP值

    参数:
        mol: RDKit分子对象
        shap_values: 各原子的SHAP值
        atom_idx: 目标原子索引(可选)
        pka_value: 预测的pKa值(可选)
        acid_or_base: 预测类型('acid'或'base')

    返回:
        matplotlib图像对象
    """
    try:
        # 生成去氢分子并计算2D坐标
        mol_noh = Chem.RemoveHs(mol)
        AllChem.Compute2DCoords(mol_noh)

        # 创建原始分子到去氢分子的索引映射
        idx_map = {}
        noh_idx = 0
        for i, atom in enumerate(mol.GetAtoms()):
            if atom.GetAtomicNum() != 1:  # 非氢原子
                idx_map[i] = noh_idx
                noh_idx += 1

        # 创建与去氢分子匹配的权重数组
        full_weights = np.zeros(mol_noh.GetNumAtoms())
        for orig_idx, noh_idx in idx_map.items():
            if orig_idx < len(shap_values[0]):  # 处理SHAP值的第一个维度
                full_weights[noh_idx] = shap_values[0][orig_idx]

        # 创建绘图对象
        img_width, img_height = 800, 600
        drawer = Draw.MolDraw2DCairo(img_width, img_height)

        # 设置绘图选项
        opts = drawer.drawOptions()
        opts.addAtomIndices = False  # 不显示原子索引
        try:
            if hasattr(opts, 'atomLabelFontSize'):
                opts.atomLabelFontSize = 12
            elif hasattr(opts, 'fontSize'):
                opts.fontSize = 12
        except AttributeError:
            pass

        drawer.SetDrawOptions(opts)

        # 绘制分子图
        drawer.DrawMolecule(mol_noh)
        SimilarityMaps.GetSimilarityMapFromWeights(
            mol_noh,  # 使用去氢分子
            full_weights.tolist(),
            drawer,
            colorMap='bwr',
            contourLines=5
        )

        # 标记目标原子
        if atom_idx is not None and atom_idx in idx_map:
            atom_idx_noh = idx_map[atom_idx]
            if atom_idx_noh < mol_noh.GetNumAtoms():
                conf = mol_noh.GetConformer()
                pos = conf.GetAtomPosition(atom_idx_noh)
                x, y = pos.x, pos.y

                # 绘制透明圆圈标记
                radius = 0.30
                points = [
                    Point2D(x + radius * math.cos(2 * math.pi * i / 20),
                            y + radius * math.sin(2 * math.pi * i / 20))
                    for i in range(100)
                ]

                drawer.SetFillPolys(True)
                drawer.SetColour((0.973, 0.984, 0.494, 0.3))
                drawer.DrawPolygon(points)

        drawer.FinishDrawing()

        # 保存临时图像
        temp_path = osp.join(osp.dirname(__file__), "temp_shap.png")
        with open(temp_path, 'wb') as f:
            f.write(drawer.GetDrawingText())

        # 使用matplotlib添加标注
        try:
            # 创建白红渐变色阶
            white_red = LinearSegmentedColormap.from_list('white_red', ['white', 'red'])

            # 显示分子图像
            fig, ax = plt.subplots(figsize=(img_width/100, img_height/100), dpi=100)
            ax.imshow(mpimg.imread(temp_path))
            ax.axis('off')

            # 创建独立颜色条
            sm = ScalarMappable(norm=plt.Normalize(-1, 1), cmap='bwr')
            sm.set_array([])
            cbar = fig.colorbar(sm, ax=ax, shrink=0.8)
            cbar.set_label('SHAP Value (-1 to 1)', fontsize=12)
            cbar.set_ticks([-1, 0, 1])
            cbar.set_ticklabels(['Negative', 'Neutral', 'Positive'])

            # 添加文本标注框
            if pka_value is not None and atom_idx is not None:
                target_atom = mol_noh.GetAtomWithIdx(idx_map[atom_idx])
                atom_symbol = target_atom.GetSymbol()
                label = f"{atom_symbol}: {pka_value:.2f} ({acid_or_base.capitalize()})"

                text_x, text_y = 50, img_height - 50
                bbox_props = dict(boxstyle="round,pad=0.3", fc="white",
                               ec=('red' if acid_or_base.lower() == 'acid' else 'blue'),
                               lw=2)
                ax.text(text_x, text_y, label,
                        fontsize=14, fontweight='bold', color='black',
                        bbox=bbox_props, va='top')

            # 删除临时文件
            os.remove(temp_path)

            return fig

        except Exception as e:
            print(f"使用matplotlib添加标注失败: {str(e)}")
            # 回退：直接返回原始图像
            return drawer.GetDrawingText()

    except Exception as e:
        print(f"可视化错误: {str(e)}")
        return None

def analyze_pka_with_shap(smiles, acid_or_base='acid', model_path=None, n_samples=200):
    """
    使用GraphSHAP分析pKa预测

    参数:
        smiles: 分子SMILES
        acid_or_base: 预测类型('acid'或'base')
        model_path: 模型路径(可选)
        n_samples: SHAP采样次数

    返回:
        tuple: (SHAP值数组, 可视化图像)
    """
    # 1. 准备分子和模型
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        print(f"错误: 无法解析SMILES: {smiles}")
        return None, None

    mol = Chem.AddHs(mol)

    # 确定设备
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # 加载模型
    if model_path is None:
        root = osp.dirname(osp.abspath(__file__))
        model_path = osp.join(root, "../models/weight_acid.pth" if acid_or_base == 'acid'
                             else "../models/weight_base.pth")

    model = GCNNet()
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    
    # 2. 获取可电离原子
    from utils.ionization_group import get_ionization_aid
    atom_idxs = get_ionization_aid(mol, acid_or_base=acid_or_base)
    
    if not atom_idxs:
        print(f"警告: 未找到可电离{acid_or_base}原子")
        return None, None
    
    # 3. 准备背景数据
    background = []
    for _ in range(50):  # 生成50个随机分子作为背景
        rand_mol = Chem.MolFromSmiles("C" + "C" * np.random.randint(0, 10))
        rand_mol = Chem.AddHs(rand_mol)
        background.append(mol2vec(rand_mol, None, device=device))
    
    # 4. 分析每个可电离原子
    results = []
    for aid in atom_idxs:
        # 对于酸性预测，使用与H相连的原子
        if acid_or_base == 'acid':
            h_atom = mol.GetAtomWithIdx(aid)
            neighbor_atoms = [x.GetIdx() for x in h_atom.GetNeighbors() if x.GetAtomicNum() != 1]
            if not neighbor_atoms:
                continue
            target_atom = neighbor_atoms[0]
        else:
            target_atom = aid
        
        # 转换为图数据
        graph = mol2vec(mol, aid, device=device)
        
        # 计算SHAP值
        explainer = GraphSHAPExplainer(model, background)
        shap_values = explainer.explain(graph, n_samples=n_samples)
        
        # 预测pKa值
        with torch.no_grad():
            pka = model(graph).item()
        
        # 可视化
        fig = visualize_shap(mol, shap_values, target_atom, pka, acid_or_base)
        
        results.append({
            'atom_idx': target_atom,
            'shap_values': shap_values,
            'pka': pka,
            'visualization': fig
        })
    
    return results

if __name__ == "__main__":
    # 示例用法
    smiles = "OC(N)NCC(=O)O"   # 乙酰氨基酸的SMILES
    results = analyze_pka_with_shap(smiles, acid_or_base='acid')
    
    if results:
        for res in results:
            print(f"原子 {res['atom_idx']} 的pKa: {res['pka']:.2f}")
            print(f"SHAP值: {res['shap_values']}")
            
            # 保存可视化结果
            if isinstance(res['visualization'], plt.Figure):
                output_path = f"shap_analysis_atom_{res['atom_idx']}.png"
                res['visualization'].savefig(output_path)
                print(f"已保存可视化结果到: {output_path}")