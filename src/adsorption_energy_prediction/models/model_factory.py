"""
模型工厂模块

该模块提供模型的创建、配置和管理功能，支持多种模型架构和配置。
"""

import logging
from typing import Dict, Any, Optional, List, Union
from pathlib import Path

# 导入模型类
from .adsorption_model import (
    AdsorptionEnergyPredictor,
    CrystalGraphConv,
    MoleculeGraphConv,
    FusionNetwork
)
from .model_configs import (
    get_model_config,
    get_config_recommendations,
    combine_configs
)


class ModelFactory:
    """模型工厂类"""
    
    def __init__(self):
        """初始化模型工厂"""
        self.logger = logging.getLogger(__name__)
        
        # 注册可用的模型类型
        self.model_registry = {
            'adsorption_predictor': AdsorptionEnergyPredictor,
            'crystal_graph_conv': CrystalGraphConv,
            'molecule_graph_conv': MoleculeGraphConv,
            'fusion_network': FusionNetwork
        }
        
        self.logger.info("模型工厂初始化完成")
    
    def create_model(self, model_type: str, config: Optional[Dict[str, Any]] = None, **kwargs) -> Any:
        """
        创建模型
        
        参数:
        ----
        model_type: str
            模型类型
        config: Optional[Dict[str, Any]]
            模型配置
        **kwargs
            额外的模型参数
            
        返回:
        ----
        Any
            创建的模型
        """
        try:
            # 检查模型类型是否可用
            if model_type not in self.model_registry:
                available_types = list(self.model_registry.keys())
                raise ValueError(f"未知的模型类型: {model_type}。可用类型: {available_types}")
            
            # 获取模型类
            model_class = self.model_registry[model_type]
            
            # 合并配置
            if config is None:
                config = {}
            final_config = {**config, **kwargs}
            
            # 创建模型
            model = model_class(**final_config)
            
            self.logger.info(f"创建 {model_type} 模型成功")
            
            # 记录模型信息
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            
            self.logger.info(f"模型参数 - 总计: {total_params:,}, 可训练: {trainable_params:,}")
            
            return model
            
        except Exception as e:
            self.logger.error(f"创建模型失败: {str(e)}")
            raise
    
    def create_adsorption_model(self, config_name: str = 'base', 
                               custom_config: Optional[Dict[str, Any]] = None) -> AdsorptionEnergyPredictor:
        """
        创建吸附能预测模型
        
        参数:
        ----
        config_name: str
            配置名称 ('base', 'small', 'large', 'deep', 'wide')
        custom_config: Optional[Dict[str, Any]]
            自定义配置
            
        返回:
        ----
        AdsorptionEnergyPredictor
            吸附能预测模型
        """
        try:
            # 获取基础配置
            base_config = get_model_config(config_name)
            
            # 合并自定义配置
            if custom_config:
                final_config = {**base_config, **custom_config}
            else:
                final_config = base_config
            
            # 创建模型
            model = self.create_model('adsorption_predictor', final_config)
            
            self.logger.info(f"创建吸附能预测模型成功，使用配置: {config_name}")
            
            return model
            
        except Exception as e:
            self.logger.error(f"创建吸附能预测模型失败: {str(e)}")
            raise
    
    def create_model_with_recommendation(self, data_size: int, complexity: str = 'medium',
                                       task_type: str = 'adsorption') -> AdsorptionEnergyPredictor:
        """
        根据数据量和复杂度推荐创建模型
        
        参数:
        ----
        data_size: int
            数据量大小
        complexity: str
            复杂度 ('low', 'medium', 'high')
        task_type: str
            任务类型
            
        返回:
        ----
        AdsorptionEnergyPredictor
            推荐的模型
        """
        try:
            # 获取推荐配置
            recommendations = get_config_recommendations(data_size, complexity, task_type)
            
            # 创建模型
            model = self.create_adsorption_model('custom', recommendations)
            
            self.logger.info(f"创建推荐模型成功 - 数据量: {data_size}, 复杂度: {complexity}")
            
            return model
            
        except Exception as e:
            self.logger.error(f"创建推荐模型失败: {str(e)}")
            raise
    
    def register_model(self, model_type: str, model_class: type) -> None:
        """
        注册新的模型类型
        
        参数:
        ----
        model_type: str
            模型类型名称
        model_class: type
            模型类
        """
        try:
            self.model_registry[model_type] = model_class
            self.logger.info(f"注册新模型类型: {model_type}")
            
        except Exception as e:
            self.logger.error(f"注册模型类型失败: {str(e)}")
            raise
    
    def list_available_models(self) -> List[str]:
        """
        列出可用的模型类型
        
        返回:
        ----
        List[str]
            可用模型类型列表
        """
        return list(self.model_registry.keys())
    
    def get_model_info(self, model_type: str) -> Dict[str, Any]:
        """
        获取模型信息
        
        参数:
        ----
        model_type: str
            模型类型
            
        返回:
        ----
        Dict[str, Any]
            模型信息
        """
        try:
            if model_type not in self.model_registry:
                raise ValueError(f"未知的模型类型: {model_type}")
            
            model_class = self.model_registry[model_type]
            
            # 获取类的文档字符串
            docstring = model_class.__doc__ or "无文档说明"
            
            # 获取初始化参数
            import inspect
            init_signature = inspect.signature(model_class.__init__)
            parameters = list(init_signature.parameters.keys())[1:]  # 排除self
            
            return {
                'model_type': model_type,
                'model_class': model_class.__name__,
                'description': docstring.strip(),
                'parameters': parameters,
                'module': model_class.__module__
            }
            
        except Exception as e:
            self.logger.error(f"获取模型信息失败: {str(e)}")
            raise


# 全局模型工厂实例
model_factory = ModelFactory()


def create_model(model_type: str, config: Optional[Dict[str, Any]] = None, **kwargs) -> Any:
    """
    创建模型的便捷函数
    
    参数:
    ----
    model_type: str
        模型类型
    config: Optional[Dict[str, Any]]
        模型配置
    **kwargs
        额外的模型参数
        
    返回:
    ----
    Any
        创建的模型
    """
    return model_factory.create_model(model_type, config, **kwargs)


def create_adsorption_model(config_name: str = 'base', 
                           custom_config: Optional[Dict[str, Any]] = None) -> AdsorptionEnergyPredictor:
    """
    创建吸附能预测模型的便捷函数
    
    参数:
    ----
    config_name: str
        配置名称
    custom_config: Optional[Dict[str, Any]]
        自定义配置
        
    返回:
    ----
    AdsorptionEnergyPredictor
        吸附能预测模型
    """
    return model_factory.create_adsorption_model(config_name, custom_config)


def create_recommended_model(data_size: int, complexity: str = 'medium') -> AdsorptionEnergyPredictor:
    """
    根据推荐创建模型的便捷函数
    
    参数:
    ----
    data_size: int
        数据量大小
    complexity: str
        复杂度
        
    返回:
    ----
    AdsorptionEnergyPredictor
        推荐的模型
    """
    return model_factory.create_model_with_recommendation(data_size, complexity)


def list_models() -> List[str]:
    """
    列出可用模型类型的便捷函数
    
    返回:
    ----
    List[str]
        可用模型类型列表
    """
    return model_factory.list_available_models()


def get_model_info(model_type: str) -> Dict[str, Any]:
    """
    获取模型信息的便捷函数
    
    参数:
    ----
    model_type: str
        模型类型
        
    返回:
    ----
    Dict[str, Any]
        模型信息
    """
    return model_factory.get_model_info(model_type)


if __name__ == "__main__":
    """测试模型工厂"""
    import logging
    
    # 设置日志
    logging.basicConfig(level=logging.INFO)
    
    print("=== 测试模型工厂 ===")
    
    # 测试列出可用模型
    available_models = list_models()
    print(f"可用模型类型: {available_models}")
    
    # 测试获取模型信息
    for model_type in available_models[:2]:  # 只测试前两个
        info = get_model_info(model_type)
        print(f"\n{model_type} 模型信息:")
        print(f"  描述: {info['description'][:50]}...")
        print(f"  参数: {info['parameters']}")
    
    # 测试创建模型
    try:
        print("\n=== 测试创建模型 ===")
        
        # 创建基础吸附能预测模型
        model = create_adsorption_model('base')
        print(f"成功创建基础吸附能预测模型")
        
        # 统计参数
        total_params = sum(p.numel() for p in model.parameters())
        print(f"模型总参数: {total_params:,}")
        
        # 创建推荐模型
        recommended_model = create_recommended_model(data_size=1000, complexity='low')
        print(f"成功创建推荐模型（小数据量，低复杂度）")
        
    except Exception as e:
        print(f"模型创建测试失败: {str(e)}")
        import traceback
        traceback.print_exc()
    
    print("\n模型工厂测试完成!")