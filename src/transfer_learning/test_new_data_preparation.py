#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
新数据准备测试脚本

该脚本用于测试prepare_new_data.py在处理new_data目录中的数据时的功能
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


def test_new_data_preparation():
    """
    测试使用new_data目录中的数据进行数据准备
    """
    logger.info("开始测试新数据准备功能")
    
    # 定义测试参数
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    
    # 根据new_data目录的结构，我们使用"合金晶面"作为晶体数据，"Model/VOC"作为分子数据
    crystals_dir = os.path.join(project_root, "new_data", "Model", "合金晶面")
    molecules_dir = os.path.join(project_root, "new_data", "Model", "VOC")
    output_dir = os.path.join(project_root, "new_data", "prepared_data")
    
    # 检查目录是否存在
    if not os.path.exists(crystals_dir):
        logger.error(f"晶体目录不存在: {crystals_dir}")
        return False
    
    if not os.path.exists(molecules_dir):
        logger.error(f"分子目录不存在: {molecules_dir}")
        return False
    
    logger.info(f"使用晶体目录: {crystals_dir}")
    logger.info(f"使用分子目录: {molecules_dir}")
    logger.info(f"输出目录: {output_dir}")
    
    # 调用prepare_new_data.py脚本
    prepare_script = os.path.join(project_root, "transfer_learning", "prepare_new_data.py")
    
    command = [
        sys.executable,
        prepare_script,
        "--crystals-dir", crystals_dir,
        "--molecules-dir", molecules_dir,
        "--output-dir", output_dir
    ]
    
    logger.info(f"执行命令: {' '.join(command)}")
    
    try:
        # 执行命令并捕获输出
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        
        logger.info("命令执行成功!")
        logger.info("标准输出:")
        logger.info(result.stdout)
        
        # 检查输出目录是否包含预期的文件
        if os.path.exists(output_dir):
            logger.info("输出目录创建成功")
            
            # 检查crystal_graphs目录
            crystal_graphs_dir = os.path.join(output_dir, "crystal_graphs")
            if os.path.exists(crystal_graphs_dir):
                crystal_files = [f for f in os.listdir(crystal_graphs_dir) if f.endswith('.pt')]
                logger.info(f"生成了 {len(crystal_files)} 个晶体图数据文件")
            else:
                logger.error("crystal_graphs目录未创建")
                return False
            
            # 检查molecule_graphs目录
            molecule_graphs_dir = os.path.join(output_dir, "molecule_graphs")
            if os.path.exists(molecule_graphs_dir):
                molecule_files = [f for f in os.listdir(molecule_graphs_dir) if f.endswith('.pt')]
                logger.info(f"生成了 {len(molecule_files)} 个分子图数据文件")
            else:
                logger.error("molecule_graphs目录未创建")
                return False
            
            # 检查JSON文件
            json_file = os.path.join(output_dir, "adsorption_data.json")
            if os.path.exists(json_file):
                logger.info(f"数据集JSON文件已创建: {json_file}")
            else:
                logger.error("数据集JSON文件未创建")
                return False
            
        else:
            logger.error("输出目录未创建")
            return False
            
    except subprocess.CalledProcessError as e:
        logger.error(f"命令执行失败，退出码: {e.returncode}")
        logger.error("标准错误输出:")
        logger.error(e.stderr)
        return False
    
    logger.info("新数据准备功能测试通过!")
    return True


if __name__ == "__main__":
    success = test_new_data_preparation()
    if success:
        logger.info("所有测试通过")
        sys.exit(0)
    else:
        logger.error("测试失败")
        sys.exit(1)