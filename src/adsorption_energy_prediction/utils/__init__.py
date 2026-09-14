"""
工具函数模块

提供项目中使用的各种实用工具函数，包括数据处理、模型工具、可视化等功能
"""

from .data_utils import (
    setup_logging,
    load_json_file,
    save_json_file,
    load_pickle_file,
    save_pickle_file,
    find_files_by_pattern,
    get_file_statistics,
    plot_training_history,
    plot_prediction_results,
    validate_cif_file,
    get_system_info,
    set_random_seed
)

from .model_utils import (
    count_model_parameters,
    analyze_model_complexity,
    save_model_checkpoint,
    load_model_checkpoint,
    compare_models,
    plot_model_architecture,
    get_model_summary,
    freeze_model_layers,
    unfreeze_model_layers,
    get_learning_rate,
    set_learning_rate,
    clip_gradients
)

__all__ = [
    # 数据工具函数
    'setup_logging',
    'load_json_file',
    'save_json_file',
    'load_pickle_file',
    'save_pickle_file',
    'find_files_by_pattern',
    'get_file_statistics',
    'plot_training_history',
    'plot_prediction_results',
    'validate_cif_file',
    'get_system_info',
    'set_random_seed',
    
    # 模型工具函数
    'count_model_parameters',
    'analyze_model_complexity',
    'save_model_checkpoint',
    'load_model_checkpoint',
    'compare_models',
    'plot_model_architecture',
    'get_model_summary',
    'freeze_model_layers',
    'unfreeze_model_layers',
    'get_learning_rate',
    'set_learning_rate',
    'clip_gradients'
]