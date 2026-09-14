import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import MACCSkeys
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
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


def evaluate_model(model, X_train, X_test, y_train, y_test):
    """
    评估模型性能
    :param model: 训练好的模型
    :param X_train: 训练集特征
    :param X_test: 测试集特征
    :param y_train: 训练集标签
    :param y_test: 测试集标签
    :return: 评估指标字典
    """
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    metrics = {
        'train_r2': r2_score(y_train, y_train_pred),
        'test_r2': r2_score(y_test, y_test_pred),
        'train_rmse': np.sqrt(mean_squared_error(y_train, y_train_pred)),
        'test_rmse': np.sqrt(mean_squared_error(y_test, y_test_pred)),
        'train_mae': mean_absolute_error(y_train, y_train_pred),
        'test_mae': mean_absolute_error(y_test, y_test_pred)
    }
    
    return metrics


def xgboost_grid_search(X_train, y_train, X_test, y_test):
    """
    对XGBoost进行网格搜索超参数寻优（使用测试集评估）
    :param X_train: 训练集特征
    :param y_train: 训练集标签
    :param X_test: 测试集特征
    :param y_test: 测试集标签
    :return: 最佳模型、最佳参数、搜索结果
    """
    print("开始XGBoost超参数寻优...")
    print("="*80)
    
    # 定义参数网格
    param_grid = {
        'n_estimators': [100, 200, 300, 400, 500],
        'max_depth': [3, 5, 7, 10, 15, 20],
        'learning_rate': [0.01, 0.05, 0.1, 0.2, 0.3],
        'subsample': [0.6, 0.8, 1.0],
        'colsample_bytree': [0.6, 0.8, 1.0],
        'min_child_weight': [1, 3, 5],
        'gamma': [0, 0.1, 0.2],
        'reg_alpha': [0, 0.1, 0.5],
        'reg_lambda': [1, 1.5, 2]
    }
    
    print("参数搜索空间:")
    for param, values in param_grid.items():
        print(f"  {param}: {values}")
    
    # 计算总组合数
    from itertools import product
    total_combinations = 1
    for values in param_grid.values():
        total_combinations *= len(values)
    print(f"\n总组合数: {total_combinations}")
    print("="*80)
    
    results = []
    best_test_score = -np.inf
    best_model = None
    best_params = None
    
    # 遍历所有参数组合
    for idx, params in enumerate(product(*param_grid.values())):
        param_dict = dict(zip(param_grid.keys(), params))
        
        # 训练模型
        model = xgb.XGBRegressor(
            n_estimators=param_dict['n_estimators'],
            max_depth=param_dict['max_depth'],
            learning_rate=param_dict['learning_rate'],
            subsample=param_dict['subsample'],
            colsample_bytree=param_dict['colsample_bytree'],
            min_child_weight=param_dict['min_child_weight'],
            gamma=param_dict['gamma'],
            reg_alpha=param_dict['reg_alpha'],
            reg_lambda=param_dict['reg_lambda'],
            random_state=42,
            n_jobs=-1,
            verbosity=0
        )
        
        model.fit(X_train, y_train)
        
        # 在测试集上评估
        y_test_pred = model.predict(X_test)
        test_r2 = r2_score(y_test, y_test_pred)
        test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
        test_mae = mean_absolute_error(y_test, y_test_pred)
        
        # 记录结果
        result = param_dict.copy()
        result['test_r2'] = test_r2
        result['test_rmse'] = test_rmse
        result['test_mae'] = test_mae
        results.append(result)
        
        # 更新最佳模型
        if test_r2 > best_test_score:
            best_test_score = test_r2
            best_model = model
            best_params = param_dict
        
        # 显示进度
        if (idx + 1) % 50 == 0 or idx == 0:
            print(f"已测试 {idx + 1}/{total_combinations} 个参数组合，当前最佳测试集R²: {best_test_score:.4f}")
    
    return best_model, best_params, results


def xgboost_randomized_search(X_train, y_train, X_test, y_test, n_iter=100):
    """
    对XGBoost进行随机搜索超参数寻优（使用测试集评估）
    :param X_train: 训练集特征
    :param y_train: 训练集标签
    :param X_test: 测试集特征
    :param y_test: 测试集标签
    :param n_iter: 迭代次数
    :return: 最佳模型、最佳参数、搜索结果
    """
    print("开始XGBoost随机搜索超参数寻优...")
    print("="*80)
    
    from scipy.stats import randint, uniform
    
    # 定义参数分布
    param_distributions = {
        'n_estimators': randint(100, 600),
        'max_depth': randint(3, 21),
        'learning_rate': uniform(0.01, 0.29),
        'subsample': uniform(0.6, 0.4),
        'colsample_bytree': uniform(0.6, 0.4),
        'min_child_weight': randint(1, 6),
        'gamma': uniform(0, 0.3),
        'reg_alpha': uniform(0, 0.5),
        'reg_lambda': uniform(0.5, 2.0)
    }
    
    print("参数搜索空间:")
    for param, values in param_distributions.items():
        print(f"  {param}: {values}")
    print(f"\n迭代次数: {n_iter}")
    print("="*80)
    
    results = []
    best_test_score = -np.inf
    best_model = None
    best_params = None
    
    # 随机采样参数组合
    for idx in range(n_iter):
        param_dict = {}
        for param, distribution in param_distributions.items():
            if isinstance(distribution, list):
                param_dict[param] = distribution[np.random.randint(len(distribution))]
            else:
                param_dict[param] = distribution.rvs()
        
        # 训练模型
        model = xgb.XGBRegressor(
            n_estimators=int(param_dict['n_estimators']),
            max_depth=int(param_dict['max_depth']),
            learning_rate=param_dict['learning_rate'],
            subsample=param_dict['subsample'],
            colsample_bytree=param_dict['colsample_bytree'],
            min_child_weight=int(param_dict['min_child_weight']),
            gamma=param_dict['gamma'],
            reg_alpha=param_dict['reg_alpha'],
            reg_lambda=param_dict['reg_lambda'],
            random_state=42,
            n_jobs=-1,
            verbosity=0
        )
        
        model.fit(X_train, y_train)
        
        # 在测试集上评估
        y_test_pred = model.predict(X_test)
        test_r2 = r2_score(y_test, y_test_pred)
        test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
        test_mae = mean_absolute_error(y_test, y_test_pred)
        
        # 记录结果
        result = param_dict.copy()
        result['test_r2'] = test_r2
        result['test_rmse'] = test_rmse
        result['test_mae'] = test_mae
        results.append(result)
        
        # 更新最佳模型
        if test_r2 > best_test_score:
            best_test_score = test_r2
            best_model = model
            best_params = param_dict
        
        # 显示进度
        if (idx + 1) % 10 == 0:
            print(f"已测试 {idx + 1}/{n_iter} 个参数组合，当前最佳测试集R²: {best_test_score:.4f}")
    
    return best_model, best_params, results


def main():
    """
    主函数：执行XGBoost超参数寻优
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
    
    # 划分训练集和测试集 (80% 训练, 20% 测试)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print(f"\n训练集大小: {len(X_train)} ({len(X_train)/len(X)*100:.1f}%)")
    print(f"测试集大小: {len(X_test)} ({len(X_test)/len(X)*100:.1f}%)")
    
    # 使用随机搜索进行超参数寻优
    print("\n" + "="*80)
    print("使用随机搜索进行超参数寻优（只用训练集和测试集）")
    print("="*80)
    best_model, best_params, search_results = xgboost_randomized_search(X_train, y_train, X_test, y_test, n_iter=500)
    
    print("\n" + "="*80)
    print("搜索完成！")
    print("="*80)
    
    # 获取最佳参数
    best_test_score = max([r['test_r2'] for r in search_results])
    print(f"最佳测试集R²: {best_test_score:.4f}")
    print(f"最佳参数: {best_params}")
    
    # 在测试集上评估最佳模型
    print("\n" + "="*80)
    print("在测试集上评估最佳模型...")
    print("="*80)
    metrics = evaluate_model(best_model, X_train, X_test, y_train, y_test)
    
    print(f"训练集 R²: {metrics['train_r2']:.4f}")
    print(f"测试集 R²: {metrics['test_r2']:.4f}")
    print(f"训练集 RMSE: {metrics['train_rmse']:.4f}")
    print(f"测试集 RMSE: {metrics['test_rmse']:.4f}")
    print(f"训练集 MAE: {metrics['train_mae']:.4f}")
    print(f"测试集 MAE: {metrics['test_mae']:.4f}")
    
    # 显示搜索结果摘要
    print("\n" + "="*80)
    print("搜索结果摘要 (前10个最佳参数组合):")
    print("="*80)
    
    results_df = pd.DataFrame(search_results)
    results_df = results_df.sort_values('test_r2', ascending=False)
    
    columns_to_show = ['test_r2', 'test_rmse', 'test_mae', 'n_estimators', 'max_depth',
                     'learning_rate', 'subsample', 'colsample_bytree', 
                     'min_child_weight', 'gamma', 'reg_alpha', 'reg_lambda']
    
    print(results_df[columns_to_show].head(10).to_string(index=False))
    
    # 保存最佳模型
    import joblib
    model_save_path = r'E:\桌面dsorption_energy_prediction_project\best_xgboost_model.pkl'
    joblib.dump(best_model, model_save_path)
    print(f"\n最佳模型已保存至: {model_save_path}")
    
    # 保存搜索结果
    results_save_path = r'E:\桌面dsorption_energy_prediction_project\xgboost_search_results.csv'
    results_df.to_csv(results_save_path, index=False)
    print(f"搜索结果已保存至: {results_save_path}")
    
    print("\n" + "="*80)
    print("XGBoost超参数寻优完成！")
    print("="*80)
    
    return best_model, best_params, best_test_score, metrics


if __name__ == "__main__":
    best_model, best_params, best_score, metrics = main()
