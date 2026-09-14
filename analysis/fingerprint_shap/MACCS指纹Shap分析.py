import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, MACCSkeys
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, AdaBoostRegressor
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import shap
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')


def load_data(file_path):
    """
    从Excel文件加载数据
    :param file_path: Excel文件路径
    :return: DataFrame
    """
    return pd.read_excel(file_path)


def compute_maccs_fingerprints(smiles_list):
    """
    从SMILES列表计算MACCS指纹
    :param smiles_list: SMILES字符串列表
    :return: 指纹矩阵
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


def evaluate_model(model, X_train, X_test, y_train, y_test, model_name):
    """
    评估模型性能
    :param model: 训练好的模型
    :param X_train: 训练集特征
    :param X_test: 测试集特征
    :param y_train: 训练集标签
    :param y_test: 测试集标签
    :param model_name: 模型名称
    :return: 评估指标字典
    """
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    metrics = {
        'model_name': model_name,
        'train_r2': r2_score(y_train, y_train_pred),
        'test_r2': r2_score(y_test, y_test_pred),
        'train_rmse': np.sqrt(mean_squared_error(y_train, y_train_pred)),
        'test_rmse': np.sqrt(mean_squared_error(y_test, y_test_pred)),
        'train_mae': mean_absolute_error(y_train, y_train_pred),
        'test_mae': mean_absolute_error(y_test, y_test_pred)
    }
    
    return metrics


def train_and_evaluate_models(X, y):
    """
    训练并评估多种机器学习模型
    :param X: 特征矩阵
    :param y: 目标变量
    :return: 所有模型的评估结果和最佳模型
    """
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    models = {
        'RandomForest': RandomForestRegressor(n_estimators=250, max_depth=20, min_samples_split=2, min_samples_leaf=2, max_features=None, bootstrap=True, random_state=42, n_jobs=-1),
        'XGBoost': xgb.XGBRegressor(n_estimators=523, max_depth=17, learning_rate=0.2311488534891126, 
                                   subsample=0.6714210618861671, colsample_bytree=0.8212199435028146, 
                                   min_child_weight=4, gamma=0.16413975170985007, reg_alpha=0.37538057880457876, 
                                   reg_lambda=1.0055532229133497, random_state=42, n_jobs=-1, verbosity=0),
        'GradientBoosting': GradientBoostingRegressor(random_state=42),
        'AdaBoost': AdaBoostRegressor(random_state=42),
        'Ridge': Ridge(random_state=42),
        'Lasso': Lasso(random_state=42, max_iter=10000),
        'ElasticNet': ElasticNet(random_state=42, max_iter=10000),
        'SVR': SVR(),
        'KNN': KNeighborsRegressor(n_jobs=-1),
        'MLP': MLPRegressor(random_state=42, max_iter=1000),
        'DecisionTree': DecisionTreeRegressor(random_state=42)
    }
    
    results = []
    trained_models = {}
    
    for name, model in models.items():
        print(f"\n正在训练 {name} 模型...")
        model.fit(X_train, y_train)
        trained_models[name] = model
        metrics = evaluate_model(model, X_train, X_test, y_train, y_test, name)
        results.append(metrics)
        print(f"{name} - 测试集 R²: {metrics['test_r2']:.4f}, RMSE: {metrics['test_rmse']:.4f}, MAE: {metrics['test_mae']:.4f}")
    
    results_df = pd.DataFrame(results)
    
    # 按测试集R²排序
    results_df = results_df.sort_values('test_r2', ascending=False)
    
    best_model_name = results_df.iloc[0]['model_name']
    best_model = trained_models[best_model_name]
    
    return results_df, best_model, best_model_name, X_train, X_test, y_train, y_test


def shap_analysis(model, X_train, X_test, model_name, save_dir):
    """
    对最佳模型进行SHAP分析
    :param model: 训练好的模型
    :param X_train: 训练集特征
    :param X_test: 测试集特征
    :param model_name: 模型名称
    :param save_dir: 保存目录
    """
    print(f"\n开始对 {model_name} 进行SHAP分析...")
    
    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
    plt.rcParams['axes.unicode_minus'] = False
    
    # 根据模型类型选择合适的SHAP解释器
    if model_name in ['RandomForest', 'XGBoost', 'GradientBoosting', 'DecisionTree']:
        explainer = shap.TreeExplainer(model)
    elif model_name in ['Ridge', 'Lasso', 'ElasticNet', 'SVR', 'KNN', 'MLP', 'AdaBoost']:
        explainer = shap.KernelExplainer(model.predict, shap.kmeans(X_train, 100))
    else:
        explainer = shap.Explainer(model.predict, X_train)
    
    # 计算SHAP值（使用较小的样本以加快速度）
    sample_size = min(100, len(X_test))
    X_sample = X_test[:sample_size]
    shap_values = explainer.shap_values(X_sample)
    
    # 1. 特征重要性图（Summary Plot）
    print("生成特征重要性图...")
    plt.figure(figsize=(12, 8))
    shap.summary_plot(shap_values, X_sample, plot_type="bar", show=False)
    plt.title(f'{model_name} - 特征重要性 (SHAP值)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{save_dir}/shap_feature_importance.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"特征重要性图已保存至: {save_dir}/shap_feature_importance.png")
    
    # 2. SHAP摘要图（Summary Plot - beeswarm）
    print("生成SHAP摘要图...")
    plt.figure(figsize=(12, 8))
    shap.summary_plot(shap_values, X_sample, show=False)
    plt.title(f'{model_name} - SHAP摘要图', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{save_dir}/shap_summary_plot.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"SHAP摘要图已保存至: {save_dir}/shap_summary_plot.png")
    
    # 3. 单个样本的SHAP解释图（Force Plot）
    print("生成单个样本的SHAP解释图...")
    for i in range(min(5, len(X_sample))):
        plt.figure(figsize=(12, 6))
        shap.force_plot(explainer.expected_value, shap_values[i], X_sample[i], matplotlib=True, show=False)
        plt.title(f'{model_name} - 样本{i+1}的SHAP解释', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'{save_dir}/shap_force_plot_sample_{i+1}.png', dpi=300, bbox_inches='tight')
        plt.close()
    print(f"单个样本SHAP解释图已保存至: {save_dir}/shap_force_plot_sample_*.png")
    
    # 4. 依赖图（Dependence Plot）- 选择最重要的前3个特征
    print("生成SHAP依赖图...")
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    top_features = np.argsort(mean_abs_shap)[-3:][::-1]
    
    for idx, feature_idx in enumerate(top_features):
        plt.figure(figsize=(10, 6))
        shap.dependence_plot(feature_idx, shap_values, X_sample, show=False)
        plt.title(f'{model_name} - 特征{feature_idx}的SHAP依赖图', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'{save_dir}/shap_dependence_plot_feature_{feature_idx}.png', dpi=300, bbox_inches='tight')
        plt.close()
    print(f"SHAP依赖图已保存至: {save_dir}/shap_dependence_plot_feature_*.png")
    
    # 计算并返回特征重要性排名
    feature_importance = pd.DataFrame({
        'feature_index': range(len(mean_abs_shap)),
        'mean_abs_shap': mean_abs_shap
    })
    feature_importance = feature_importance.sort_values('mean_abs_shap', ascending=False)
    
    return feature_importance, shap_values


def main():
    """
    主函数：执行完整的模型训练、评估和SHAP分析流程
    """
    # 加载数据
    print("正在加载数据...")
    file_path = r'E:\桌面dsorption_energy_prediction_project\merged_adsorption_molecular_data.xlsx'
    df = load_data(file_path)
    print(f"数据加载完成，共 {len(df)} 条记录")
    
    # 计算MACCS指纹
    print("\n正在计算MACCS指纹...")
    X, valid_indices = compute_maccs_fingerprints(df['SMILES'].tolist())
    y = df.loc[valid_indices, '吸附能 (eV)'].values
    print(f"指纹计算完成，有效数据 {len(X)} 条")
    print(f"指纹维度: {X.shape[1]}")
    
    # 训练并评估模型
    print("\n开始训练和评估模型...")
    results_df, best_model, best_model_name, X_train, X_test, y_train, y_test = train_and_evaluate_models(X, y)
    
    # 显示所有模型结果
    print("\n" + "="*80)
    print("所有模型评估结果（按测试集R²降序排列）:")
    print("="*80)
    print(results_df.to_string(index=False))
    
    # 保存所有模型性能
    results_save_path = r'E:\桌面dsorption_energy_prediction_project\model_performance_results.csv'
    results_df.to_csv(results_save_path, index=False, encoding='utf-8-sig')
    print(f"\n所有模型性能已保存至: {results_save_path}")
    
    # 显示最佳模型
    print("\n" + "="*80)
    print(f"最佳模型: {best_model_name}")
    print("="*80)
    best_metrics = results_df[results_df['model_name'] == best_model_name].iloc[0]
    print(f"训练集 R²: {best_metrics['train_r2']:.4f}")
    print(f"测试集 R²: {best_metrics['test_r2']:.4f}")
    print(f"测试集 RMSE: {best_metrics['test_rmse']:.4f}")
    print(f"测试集 MAE: {best_metrics['test_mae']:.4f}")
    
    # 保存最佳模型
    import joblib
    model_save_path = r'E:\桌面dsorption_energy_prediction_project\best_adsorption_model.pkl'
    joblib.dump(best_model, model_save_path)
    print(f"\n最佳模型已保存至: {model_save_path}")
    
    # SHAP分析
    save_dir = r'E:\桌面dsorption_energy_prediction_project\shap_analysis'
    import os
    os.makedirs(save_dir, exist_ok=True)
    
    feature_importance, shap_values = shap_analysis(best_model, X_train, X_test, best_model_name, save_dir)
    
    # 显示特征重要性排名
    print("\n" + "="*80)
    print("特征重要性排名（前20个特征）:")
    print("="*80)
    print(feature_importance.head(20).to_string(index=False))
    
    # 保存特征重要性
    feature_importance.to_csv(f'{save_dir}/feature_importance.csv', index=False)
    print(f"\n特征重要性已保存至: {save_dir}/feature_importance.csv")
    
    print("\n" + "="*80)
    print("分析完成！所有SHAP图表已保存至:", save_dir)
    print("="*80)
    
    return best_model, best_model_name, feature_importance


if __name__ == "__main__":
    best_model, model_name, feature_importance = main()
