"""
PCA可视化分析程序
使用MACCS指纹进行PCA降维，绘制PC1-PC2散点图，颜色表示吸附能
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem import MACCSkeys
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import warnings

warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False


def load_data(file_path):
    """
    加载Excel数据
    :param file_path: Excel文件路径
    :return: DataFrame
    """
    df = pd.read_excel(file_path)
    return df


def compute_maccs_fingerprints(smiles_list):
    """
    从SMILES列表计算MACCS指纹
    :param smiles_list: SMILES字符串列表
    :return: 指纹矩阵, 有效索引
    """
    fingerprints = []
    valid_indices = []
    
    for idx, smiles in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            fp = MACCSkeys.GenMACCSKeys(mol)
            fingerprints.append(np.array(fp))
            valid_indices.append(idx)
    
    return np.array(fingerprints), valid_indices


def perform_pca(X, n_components=2):
    """
    执行PCA降维
    :param X: 特征矩阵
    :param n_components: 主成分数量
    :return: PCA结果对象, 降维后的数据
    """
    # 标准化数据
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 执行PCA
    pca = PCA(n_components=n_components)
    X_pca = pca.fit_transform(X_scaled)
    
    return pca, X_pca


def plot_pca_scatter(X_pca, y, pca, save_path=None):
    """
    绘制PCA散点图，颜色表示吸附能
    :param X_pca: PCA降维后的数据
    :param y: 吸附能数据
    :param pca: PCA对象
    :param save_path: 保存路径
    """
    plt.figure(figsize=(12, 10))
    
    # 创建散点图，颜色表示吸附能
    scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap='RdYlBu_r', 
                          alpha=0.7, s=50, edgecolors='black', linewidth=0.5)
    
    # 添加颜色条
    cbar = plt.colorbar(scatter)
    cbar.set_label('吸附能 (eV)', fontsize=14, fontweight='bold')
    cbar.ax.tick_params(labelsize=12)
    
    # 设置坐标轴标签
    plt.xlabel('PC1 (解释方差: {:.2f}%)'.format(pca.explained_variance_ratio_[0] * 100), 
               fontsize=14, fontweight='bold')
    plt.ylabel('PC2 (解释方差: {:.2f}%)'.format(pca.explained_variance_ratio_[1] * 100), 
               fontsize=14, fontweight='bold')
    
    # 设置标题
    plt.title('PCA可视化：MACCS指纹与吸附能的关系', fontsize=16, fontweight='bold', pad=20)
    
    # 设置刻度标签大小
    plt.tick_params(axis='both', which='major', labelsize=12)
    
    # 添加网格
    plt.grid(True, alpha=0.3, linestyle='--')
    
    # 调整布局
    plt.tight_layout()
    
    # 保存图片
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"图片已保存至: {save_path}")
    
    plt.show()


def plot_pca_3d(X_pca, y, save_path=None):
    """
    绘制3D PCA散点图
    :param X_pca: PCA降维后的数据
    :param y: 吸附能数据
    :param save_path: 保存路径
    """
    from mpl_toolkits.mplot3d import Axes3D
    
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # 创建3D散点图
    scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], y, c=y, cmap='RdYlBu_r', 
                         alpha=0.7, s=50, edgecolors='black', linewidth=0.5)
    
    # 添加颜色条
    cbar = plt.colorbar(scatter, ax=ax, shrink=0.5)
    cbar.set_label('吸附能 (eV)', fontsize=14, fontweight='bold')
    cbar.ax.tick_params(labelsize=12)
    
    # 设置坐标轴标签
    ax.set_xlabel('PC1', fontsize=14, fontweight='bold')
    ax.set_ylabel('PC2', fontsize=14, fontweight='bold')
    ax.set_zlabel('吸附能 (eV)', fontsize=14, fontweight='bold')
    
    # 设置标题
    ax.set_title('3D PCA可视化：MACCS指纹与吸附能的关系', fontsize=16, fontweight='bold', pad=20)
    
    # 设置刻度标签大小
    ax.tick_params(axis='both', which='major', labelsize=12)
    
    # 调整视角
    ax.view_init(elev=20, azim=45)
    
    plt.tight_layout()
    
    # 保存图片
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"3D图片已保存至: {save_path}")
    
    plt.show()


def print_pca_summary(pca, X):
    """
    打印PCA分析摘要
    :param pca: PCA对象
    :param X: 原始特征矩阵
    """
    print("\n" + "="*80)
    print("PCA分析摘要")
    print("="*80)
    print(f"原始特征维度: {X.shape[1]}")
    print(f"降维后维度: {pca.n_components_}")
    print(f"\n各主成分解释方差比:")
    for i, ratio in enumerate(pca.explained_variance_ratio_):
        print(f"  PC{i+1}: {ratio*100:.2f}%")
    print(f"\n前{pca.n_components_}个主成分累计解释方差比: {sum(pca.explained_variance_ratio_)*100:.2f}%")
    print("="*80 + "\n")


def save_analysis_results(X, X_pca, y, smiles_list, valid_indices, pca, save_path):
    """
    保存分析结果的原始数据
    :param X: 原始MACCS指纹矩阵
    :param X_pca: PCA降维后的数据
    :param y: 吸附能数据
    :param smiles_list: SMILES字符串列表
    :param valid_indices: 有效索引
    :param pca: PCA对象
    :param save_path: 保存路径
    """
    print("\n正在保存分析结果...")
    
    # 创建结果DataFrame
    results_df = pd.DataFrame({
        'SMILES': [smiles_list[i] for i in valid_indices],
        '吸附能_eV': y,
        'PC1': X_pca[:, 0],
        'PC2': X_pca[:, 1]
    })
    
    # 添加MACCS指纹列
    for i in range(X.shape[1]):
        results_df[f'MACCS_{i}'] = X[:, i]
    
    # 保存到CSV
    results_df.to_csv(save_path, index=False, encoding='utf-8-sig')
    print(f"分析结果已保存至: {save_path}")
    
    # 保存PCA模型信息
    pca_info_path = save_path.replace('.csv', '_pca_info.csv')
    pca_info_df = pd.DataFrame({
        '主成分': [f'PC{i+1}' for i in range(len(pca.explained_variance_ratio_))],
        '解释方差比': pca.explained_variance_ratio_,
        '累计解释方差比': np.cumsum(pca.explained_variance_ratio_)
    })
    pca_info_df.to_csv(pca_info_path, index=False, encoding='utf-8-sig')
    print(f"PCA模型信息已保存至: {pca_info_path}")


def main():
    """
    主函数
    """
    # 加载数据
    print("正在加载数据...")
    file_path = r"E:\桌面dsorption_energy_prediction_project\merged_adsorption_molecular_data.xlsx"
    df = load_data(file_path)
    print(f"数据加载完成，共 {len(df)} 条记录")
    
    # 提取SMILES和吸附能
    smiles_list = df['SMILES'].tolist()
    adsorption_energy = df['吸附能 (eV)'].values
    
    # 计算MACCS指纹
    print("\n正在计算MACCS指纹...")
    X, valid_indices = compute_maccs_fingerprints(smiles_list)
    y = adsorption_energy[valid_indices]
    print(f"MACCS指纹计算完成，有效分子数: {len(X)}")
    print(f"指纹维度: {X.shape[1]}")
    
    # 执行PCA
    print("\n正在执行PCA降维...")
    pca, X_pca = perform_pca(X, n_components=2)
    print_pca_summary(pca, X)
    
    # 绘制2D散点图
    print("\n正在绘制2D PCA散点图...")
    plot_pca_scatter(X_pca, y, pca, save_path=r"E:\桌面dsorption_energy_prediction_project\pca_visualization_2d.png")
    
    # 绘制3D散点图
    print("\n正在绘制3D PCA散点图...")
    plot_pca_3d(X_pca, y, save_path=r"E:\桌面dsorption_energy_prediction_project\pca_visualization_3d.png")
    
    # 保存分析结果
    save_analysis_results(X, X_pca, y, smiles_list, valid_indices, pca, 
                         save_path=r"E:\桌面dsorption_energy_prediction_project\pca_analysis_results.csv")
    
    print("\n" + "="*80)
    print("PCA可视化分析完成！")
    print("="*80)


if __name__ == "__main__":
    main()
