#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
批量吸附能预测脚本

该脚本用于批量运行多个晶体-分子对的吸附能预测，并将结果保存到CSV文件中。
"""

import os
import sys
import subprocess
import csv
import logging
from datetime import datetime
from typing import List, Dict, Tuple

# 设置日志配置
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('batch_prediction.log', encoding='utf-8')
    ]
)
logger = logging.getLogger(__name__)


def get_crystal_info() -> Dict[int, Tuple[str, str, str]]:
    """
    获取晶体对应的晶面信息
    
    返回:
        Dict[int, Tuple[str, str, str]]: 晶体ID到(miller_h, miller_k, miller_l)的映射
    """
    # 晶体对应的晶面信息（根据用户提供的表格）
    crystal_faces = {
        1: ('1', '1', '1'),   # Pt (111)
        2: ('1', '1', '1'),   # Pd (111)
        3: ('1', '1', '1'),   # Au (111)
        4: ('1', '0', '0'),   # Fe (100)
        5: ('0', '0', '1'),   # Ti (0001)
        6: ('1', '1', '1'),   # Ag (111)
        7: ('1', '1', '1'),   # Ni (111)
        8: ('1', '1', '1'),   # Cu (111)
        9: ('1', '1', '0'),   # Mo (110)
        10: ('1', '1', '1'),  # Ru (111)
        11: ('1', '0', '0'),  # PtRu (100)
        12: ('1', '0', '0'),  # ZnCu (100)
        13: ('2', '1', '0'),  # FeCo (210)
        14: ('1', '1', '1'),  # CuAu (111)
        15: ('1', '1', '1'),  # PtBi (111)
        16: ('1', '0', '0'),  # IrRh (100)
        17: ('1', '0', '1'),  # Co3Mo (101)
        18: ('1', '1', '0'),  # NiFe (110)
        19: ('1', '0', '0'),  # Ag3Pt (100)
        20: ('0', '0', '2')   # Ti3Al (0002)
    }
    return crystal_faces


def get_crystal_files() -> List[str]:
    """
    获取所有晶体CIF文件路径
    
    返回:
        List[str]: 晶体CIF文件路径列表
    """
    base_path = r"C:\Users\Lost\Desktop\VOCs\Alloy+VOCs\Model\合金晶面"
    crystal_files = []
    
    for i in range(1, 21):
        file_path = os.path.join(base_path, f"{i}.cif")
        if os.path.exists(file_path):
            crystal_files.append(file_path)
        else:
            logger.warning(f"晶体文件不存在: {file_path}")
    
    return crystal_files


def get_molecule_files() -> List[str]:
    """
    获取所有分子CIF文件路径
    
    返回:
        List[str]: 分子CIF文件路径列表
    """
    molecule_files = [
        r"C:\Users\Lost\Desktop\VOCs\Alloy+VOCs\Model\VOC\7-CH3CN.cif",
        r"C:\Users\Lost\Desktop\VOCs\Alloy+VOCs\Model\VOC\8-CH3SH.cif",
        r"C:\Users\Lost\Desktop\VOCs\Alloy+VOCs\Model\VOC\10-c4h4s.cif",
        r"C:\Users\Lost\Desktop\VOCs\Alloy+VOCs\Model\VOC\11-CH2Cl2.cif",
        r"C:\Users\Lost\Desktop\VOCs\Alloy+VOCs\Model\VOC\12-C6H5Cl.cif",
        r"C:\Users\Lost\Desktop\VOCs\Alloy+VOCs\Model\VOC\6-CH3NH2.cif"
    ]
    
    # 验证文件是否存在
    valid_files = []
    for file_path in molecule_files:
        if os.path.exists(file_path):
            valid_files.append(file_path)
        else:
            logger.warning(f"分子文件不存在: {file_path}")
    
    return valid_files


def run_prediction(crystal_path: str, molecule_path: str, miller_h: str, miller_k: str, miller_l: str) -> Dict:
    """
    运行单个预测任务
    
    参数:
        crystal_path: 晶体CIF文件路径
        molecule_path: 分子CIF文件路径
        miller_h: 密勒指数h
        miller_k: 密勒指数k
        miller_l: 密勒指数l
    
    返回:
        Dict: 预测结果信息
    """
    # 构建命令
    cmd = [
        sys.executable,
        "src/adsorption_energy_prediction/prediction/single_predict.py",
        "--crystal", crystal_path,
        "--molecule", molecule_path,
        "--miller-h", miller_h,
        "--miller-k", miller_k,
        "--miller-l", miller_l
    ]
    
    try:
        logger.info(f"运行预测: {os.path.basename(crystal_path)} + {os.path.basename(molecule_path)} + ({miller_h}{miller_k}{miller_l})")
        
        # 运行命令
        result = subprocess.run(cmd, capture_output=True, text=True, cwd="d:\\Projects\\adsorption_energy_prediction_project")
        
        # 解析结果
        predicted_energy = None
        if result.returncode == 0:
            # 从输出中提取预测能量
            for line in result.stdout.split('\n'):
                if "预测吸附能:" in line:
                    predicted_energy = line.split('预测吸附能:')[1].strip().split(' ')[0]
                    break
            
            if predicted_energy:
                logger.info(f"预测成功: 吸附能 = {predicted_energy} eV")
                return {
                    "status": "success",
                    "crystal": os.path.basename(crystal_path),
                    "molecule": os.path.basename(molecule_path),
                    "miller_h": miller_h,
                    "miller_k": miller_k,
                    "miller_l": miller_l,
                    "predicted_energy": predicted_energy,
                    "error": ""
                }
            else:
                logger.error(f"无法从输出中提取预测能量")
                return {
                    "status": "error",
                    "crystal": os.path.basename(crystal_path),
                    "molecule": os.path.basename(molecule_path),
                    "miller_h": miller_h,
                    "miller_k": miller_k,
                    "miller_l": miller_l,
                    "predicted_energy": None,
                    "error": "无法提取预测能量"
                }
        else:
            logger.error(f"预测失败: {result.stderr[:200]}...")
            return {
                "status": "error",
                "crystal": os.path.basename(crystal_path),
                "molecule": os.path.basename(molecule_path),
                "miller_h": miller_h,
                "miller_k": miller_k,
                "miller_l": miller_l,
                "predicted_energy": None,
                "error": result.stderr[:500]
            }
            
    except Exception as e:
        logger.error(f"运行预测时发生异常: {str(e)}")
        return {
            "status": "error",
            "crystal": os.path.basename(crystal_path),
            "molecule": os.path.basename(molecule_path),
            "miller_h": miller_h,
            "miller_k": miller_k,
            "miller_l": miller_l,
            "predicted_energy": None,
            "error": str(e)
        }


def save_results(results: List[Dict], output_file: str = "batch_prediction_results.csv"):
    """
    保存批量预测结果到CSV文件
    
    参数:
        results: 预测结果列表
        output_file: 输出文件路径
    """
    # 定义CSV字段
    fieldnames = [
        "status", "crystal", "molecule", 
        "miller_h", "miller_k", "miller_l", 
        "predicted_energy", "error"
    ]
    
    try:
        with open(output_file, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            for result in results:
                writer.writerow(result)
        
        logger.info(f"批量预测结果已保存到: {output_file}")
        
    except Exception as e:
        logger.error(f"保存结果失败: {str(e)}")


def main():
    """
    主函数
    """
    logger.info("开始批量吸附能预测")
    
    # 获取晶体和分子文件
    crystal_files = get_crystal_files()
    molecule_files = get_molecule_files()
    crystal_faces = get_crystal_info()
    
    logger.info(f"找到 {len(crystal_files)} 个晶体文件")
    logger.info(f"找到 {len(molecule_files)} 个分子文件")
    
    if not crystal_files or not molecule_files:
        logger.error("没有找到有效的晶体或分子文件，程序退出")
        sys.exit(1)
    
    # 运行所有组合的预测
    results = []
    total_combinations = len(crystal_files) * len(molecule_files)
    current = 0
    
    for i, crystal_path in enumerate(crystal_files):
        # 提取晶体ID
        crystal_id = i + 1
        if crystal_id not in crystal_faces:
            logger.warning(f"晶体 {crystal_id} 没有对应的晶面信息，跳过")
            continue
        
        miller_h, miller_k, miller_l = crystal_faces[crystal_id]
        
        for molecule_path in molecule_files:
            current += 1
            logger.info(f"进度: {current}/{total_combinations}")
            
            result = run_prediction(
                crystal_path, 
                molecule_path, 
                miller_h, 
                miller_k, 
                miller_l
            )
            results.append(result)
            
            # 每完成10个预测保存一次结果
            if current % 10 == 0:
                save_results(results)
    
    # 保存最终结果
    save_results(results)
    
    # 统计结果
    success_count = sum(1 for r in results if r["status"] == "success")
    error_count = sum(1 for r in results if r["status"] == "error")
    
    logger.info("=" * 60)
    logger.info("批量预测完成")
    logger.info(f"总组合数: {total_combinations}")
    logger.info(f"成功预测: {success_count}")
    logger.info(f"预测失败: {error_count}")
    logger.info(f"成功率: {success_count/total_combinations*100:.2f}%")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()