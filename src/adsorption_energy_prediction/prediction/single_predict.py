#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
单组样本预测程序 - 吸附能预测

该程序提供简单的命令行界面，用于预测单个晶体-分子对的吸附能。
使用已经训练好的模型进行推理。

# 使用默认参数（推荐）
python src/adsorption_energy_prediction/prediction/single_predict.py --crystal E:\桌面dsorption_energy_prediction_project/data/crystals/mp-20112.cif --molecule E:\桌面dsorption_energy_prediction_project/data/molecules/ads_017_starCstarC.cif --miller-h 2 --miller-k 0 --miller-l 1

# 指定自定义参数
python src/adsorption_energy_prediction/prediction/single_predict.py --crystal data/crystals/mp-1.cif --molecule data/molecules/molecule_1.cif --miller-h 1 --miller-k 0 --miller-l 0 --model path/to/model.pt --config path/to/config.json --atom-init path/to/atom_init.json

"""

import os
import sys
import argparse
import json
import logging
from pathlib import Path
from typing import Dict, Any, Optional

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from prediction.predictor import AdsorptionPredictor


def setup_logging(log_level: str = 'INFO') -> logging.Logger:
    """设置日志配置"""
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('single_prediction.log', encoding='utf-8')
        ]
    )
    return logging.getLogger(__name__)


def parse_arguments() -> argparse.Namespace:
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description='单组样本吸附能预测程序',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
    # 基本预测
    python single_predict.py --crystal data/crystals/mp-1.cif --molecule data/molecules/molecule_1.cif --miller-h 1 --miller-k 0 --miller-l 0
    
    # 指定模型路径和输出文件
    python single_predict.py --crystal crystal.cif --molecule molecule.cif --miller-h 1 --miller-k 1 --miller-l 1 --model path/to/model.pt --output result.json
    
    # 详细输出模式
    python single_predict.py --crystal crystal.cif --molecule molecule.cif --miller-h 2 --miller-k 0 --miller-l 0 --verbose
        """
    )
    
    # 必需参数
    parser.add_argument('--crystal', '-c', required=True, 
                       help='晶体CIF文件路径')
    parser.add_argument('--molecule', '-m', required=True,
                       help='分子CIF文件路径')
    parser.add_argument('--miller-h', type=int, required=True,
                       help='密勒指数 h')
    parser.add_argument('--miller-k', type=int, required=True,
                       help='密勒指数 k')
    parser.add_argument('--miller-l', type=int, required=True,
                       help='密勒指数 l')
    
    # 可选参数
    parser.add_argument('--model', default='E:\桌面dsorption_energy_prediction_project/pretraining/oc22_base/checkpoints/best_model.pt',
                       help='模型文件路径 (默认: E:\桌面dsorption_energy_prediction_project/pretraining/oc22_base/checkpoints/best_model.pt)')
    parser.add_argument('--config', default='E:\桌面dsorption_energy_prediction_project/pretraining/oc22_base/training_config.json',
                       help='配置文件路径 (默认: E:\桌面dsorption_energy_prediction_project/pretraining/oc22_base/training_config.json)')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto',
                       help='计算设备 (默认: auto)')
    parser.add_argument('--atom-init', default='src/adsorption_energy_prediction/features/atom_init.json',
                       help='原子初始化文件路径 (默认: src/adsorption_energy_prediction/features/atom_init.json)')
    parser.add_argument('--output', '-o', 
                       help='输出结果文件路径 (JSON格式)')
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='详细输出模式')
    
    return parser.parse_args()


def validate_inputs(args: argparse.Namespace, logger: logging.Logger) -> bool:
    """验证输入参数"""
    # 检查文件是否存在
    if not os.path.exists(args.crystal):
        logger.error(f"晶体CIF文件不存在: {args.crystal}")
        return False
    
    if not os.path.exists(args.molecule):
        logger.error(f"分子CIF文件不存在: {args.molecule}")
        return False
    
    if not os.path.exists(args.model):
        logger.error(f"模型文件不存在: {args.model}")
        return False
    
    if args.config and not os.path.exists(args.config):
        logger.error(f"配置文件不存在: {args.config}")
        return False
    
    if hasattr(args, 'atom_init') and args.atom_init and not os.path.exists(args.atom_init):
        logger.error(f"原子初始化文件不存在: {args.atom_init}")
        return False
    
    # 验证密勒指数
    if not all(isinstance(x, int) for x in [args.miller_h, args.miller_k, args.miller_l]):
        logger.error("密勒指数必须是整数")
        return False
    
    return True


def create_surface_info(h: int, k: int, l: int) -> Dict[str, Any]:
    """创建表面信息字典"""
    return {
        'miller_h': h,
        'miller_k': k,
        'miller_l': l,
        'surface_family': f"({h}{k}{l})",  # 表面族
        'description': f"密勒指数 ({h} {k} {l}) 表面"
    }


def format_prediction_result(result: Dict[str, Any]) -> str:
    """格式化预测结果输出"""
    output = []
    output.append("=" * 60)
    output.append("吸附能预测结果")
    output.append("=" * 60)
    
    # 基本信息
    output.append(f"晶体文件: {result['crystal_cif']}")
    output.append(f"分子文件: {result['molecule_cif']}")
    output.append(f"表面信息: {result['surface_info']['description']}")
    
    # 预测结果
    energy = result['predicted_adsorption_energy']
    output.append(f"预测吸附能: {energy:.4f} eV")
    
    # 能量范围解释
    if energy < -2.0:
        interpretation = "强吸附 (Strong adsorption)"
    elif energy < -0.5:
        interpretation = "中等吸附 (Moderate adsorption)"
    elif energy < 0.0:
        interpretation = "弱吸附 (Weak adsorption)"
    else:
        interpretation = "不吸附/排斥 (No adsorption/Repulsion)"
    
    output.append(f"吸附强度: {interpretation}")
    
    # 时间戳
    output.append(f"预测时间: {result['prediction_timestamp']}")
    
    output.append("=" * 60)
    
    return "\n".join(output)


def main():
    """主函数"""
    # 解析参数
    args = parse_arguments()
    
    # 设置日志
    log_level = 'DEBUG' if args.verbose else 'INFO'
    logger = setup_logging(log_level)
    
    logger.info("开始单组样本吸附能预测")
    logger.info(f"命令行参数: {vars(args)}")
    
    # 验证输入
    if not validate_inputs(args, logger):
        logger.error("输入验证失败，程序退出")
        sys.exit(1)
    
    try:
        # 创建预测器
        logger.info("正在初始化预测器...")
        # 强制使用CPU设备以确保兼容性
        device = 'cpu' if args.device == 'auto' else args.device
        predictor = AdsorptionPredictor(
            model_path=args.model,
            config_path=args.config,
            atom_init_file=args.atom_init,
            device=device
        )
        
        # 获取模型信息
        model_info = predictor.get_model_info()
        logger.info(f"模型信息: {json.dumps(model_info, indent=2, ensure_ascii=False)}")
        
        # 创建表面信息
        surface_info = create_surface_info(
            args.miller_h, args.miller_k, args.miller_l
        )
        
        logger.info(f"表面信息: {surface_info}")
        
        # 执行预测
        logger.info("开始预测...")
        try:
            result = predictor.predict_single(
                crystal_cif_path=args.crystal,
                molecule_cif_path=args.molecule,
                surface_info=surface_info
            )
            
            # 验证预测结果包含必要的信息
            required_keys = ['crystal_cif', 'molecule_cif', 'surface_info', 'predicted_adsorption_energy', 'prediction_timestamp']
            missing_keys = [key for key in required_keys if key not in result]
            if missing_keys:
                logger.error(f"预测结果缺少必要字段: {missing_keys}")
                raise ValueError(f"预测结果不完整，缺少字段: {missing_keys}")
            
            # 格式化输出结果
            formatted_output = format_prediction_result(result)
            print(formatted_output)
            
            # 保存结果到文件
            if args.output:
                with open(args.output, 'w', encoding='utf-8') as f:
                    json.dump(result, f, indent=2, ensure_ascii=False)
                logger.info(f"预测结果已保存到: {args.output}")
            
            logger.info("预测完成")
            
        except Exception as prediction_error:
            logger.error(f"预测执行失败: {str(prediction_error)}")
            if "atom_idx" in str(prediction_error):
                logger.error("这可能是原子索引格式问题，请确保预测器已修复")
            raise
        
    except Exception as e:
        logger.error(f"预测过程中发生错误: {str(e)}")
        if args.verbose:
            import traceback
            logger.error(f"详细错误信息:\n{traceback.format_exc()}")
        sys.exit(1)


if __name__ == "__main__":
    main()