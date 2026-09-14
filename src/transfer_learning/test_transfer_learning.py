#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
迁移学习测试脚本

该脚本用于测试使用新准备的数据进行迁移学习的完整流程
"""

import os
import sys
import subprocess
import logging

# 设置日志配置
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# 添加项目根目录到Python路径
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


def test_transfer_learning():
    """
    测试迁移学习完整流程
    """
    logger.info("开始测试迁移学习完整流程")
    
    # 定义测试参数
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    
    # 预训练模型路径
    pretrained_model = os.path.join(project_root, "pretraining/oc22_base", "checkpoints", "best_model.pt")
    
    # 新准备的数据路径
    new_data = os.path.join(project_root, "new_data", "prepared_data", "adsorption_data.json")
    
    # 迁移学习脚本路径
    transfer_script = os.path.join(project_root, "transfer_learning", "transfer_learning.py")
    
    # 配置文件路径
    config_file = os.path.join(project_root, "transfer_learning", "config.json")
    
    # 输出目录
    output_dir = os.path.join(project_root, "new_data", "transfer_learning_results")
    
    # 检查文件是否存在
    if not os.path.exists(pretrained_model):
        logger.error(f"预训练模型不存在: {pretrained_model}")
        return False
    
    if not os.path.exists(new_data):
        logger.error(f"新数据不存在: {new_data}")
        return False
    
    if not os.path.exists(transfer_script):
        logger.error(f"迁移学习脚本不存在: {transfer_script}")
        return False
    
    if not os.path.exists(config_file):
        logger.error(f"配置文件不存在: {config_file}")
        return False
    
    logger.info(f"使用预训练模型: {pretrained_model}")
    logger.info(f"使用新数据: {new_data}")
    logger.info(f"使用配置文件: {config_file}")
    logger.info(f"输出目录: {output_dir}")
    
    # 构建命令
    command = [
        sys.executable,
        transfer_script,
        "--config", config_file,
        "--pretrained-model", pretrained_model,
        "--new-data", new_data,
        "--output-dir", output_dir,
        "--crystal-graph-dir", os.path.join(project_root, "new_data", "prepared_data", "crystal_graphs"),
        "--molecule-graph-dir", os.path.join(project_root, "new_data", "prepared_data", "molecule_graphs"),
        "--freeze-layers", "2",  # 冻结前2层
        "--lr", "0.0001",
        "--batch-size", "16",  # 使用较小的批次大小，因为新数据量可能较小
        "--epochs", "10"  # 先进行少量轮次测试
    ]
    
    logger.info(f"执行命令: {' '.join(command)}")
    
    try:
        # 执行命令并实时显示输出
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        
        # 实时打印输出
        for line in process.stdout:
            logger.info(line.strip())
        
        # 等待进程完成
        process.wait()
        
        if process.returncode != 0:
            logger.error(f"迁移学习测试失败，退出码: {process.returncode}")
            return False
            
    except Exception as e:
        logger.error(f"执行迁移学习脚本时发生错误: {str(e)}")
        return False
    
    logger.info("迁移学习测试完成!")
    logger.info(f"结果保存到: {output_dir}")
    return True


if __name__ == "__main__":
    success = test_transfer_learning()
    if success:
        logger.info("迁移学习测试成功")
        sys.exit(0)
    else:
        logger.error("迁移学习测试失败")
        sys.exit(1)