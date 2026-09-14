"""
吸附能预测Web应用

该应用提供Web界面，允许用户上传晶体和分子的CIF文件，
输入晶面信息，并预测吸附能。
"""

import os
import sys
import logging
import torch
import numpy as np
from pathlib import Path
from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
from typing import Dict, Any, List, Optional

# 添加项目根目录与 src 目录到 Python 路径（重组后核心包位于 src/adsorption_energy_prediction）
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))
sys.path.append(str(project_root / 'src'))

from adsorption_energy_prediction.models.adsorption_model import AdsorptionEnergyPredictor
from adsorption_energy_prediction.features.crystal_graph import CrystalGraphConverter
from adsorption_energy_prediction.features.molecule_graph import MoleculeGraphConverter

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 创建Flask应用
app = Flask(__name__, 
            template_folder='templates',
            static_folder='static')

# 配置
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['ALLOWED_EXTENSIONS'] = {'cif'}

# 允许的文件扩展名
def allowed_file(filename: str) -> bool:
    """检查文件扩展名是否允许"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

# 全局变量存储模型
model = None
device = None
atom_init_json = None

def load_model():
    """加载预训练模型"""
    global model, device, atom_init_json
    
    try:
        # 设置设备 - 强制使用CPU以避免CUDA兼容性问题
        device = torch.device('cpu')
        logger.info(f"使用设备: {device}")
        
        # 模型路径（最终选定模型 = exp07：ads0929 数据 + 从 exp06 起训 + 冻结分子层，MAE 0.051/RMSE 0.078）
        model_path = project_root / 'experiments' / 'transfer_learning' / 'exp07_ads0929_freezemol_from_exp06' / 'transfer_learning_results' / 'best_model.pt'
        
        if not model_path.exists():
            logger.warning(f"模型文件不存在: {model_path}")
            return False
        
        # 加载模型
        checkpoint = torch.load(model_path, map_location=device)
        
        # 获取模型配置
        if 'model_config' in checkpoint:
            model_config = checkpoint['model_config']
        else:
            model_config = {
                'atom_fea_len': 92,
                'crystal_nbr_fea_len': 41,
                'molecule_nbr_fea_len': 41,
                'crystal_conv_num': 2,
                'molecule_conv_num': 2,
                'fusion_hidden_dim': 128,
                'fusion_num_layers': 2
            }
        
        # 创建模型
        model = AdsorptionEnergyPredictor(**model_config)
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(device)
        model.eval()
        
        # 加载原子初始化文件（重组后位于 src/adsorption_energy_prediction/features/）
        atom_init_path = project_root / 'src' / 'adsorption_energy_prediction' / 'features' / 'atom_init.json'
        if atom_init_path.exists():
            atom_init_json = str(atom_init_path)
            logger.info(f"原子初始化文件: {atom_init_json}")
        else:
            logger.warning(f"原子初始化文件不存在: {atom_init_path}")
            atom_init_json = None
        
        logger.info("模型加载成功")
        return True
        
    except Exception as e:
        logger.error(f"模型加载失败: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())
        return False

def cif_to_graph_features(cif_file: str, is_crystal: bool = True) -> Dict[str, Any]:
    """
    将CIF文件转换为图特征
    
    参数:
    ----
    cif_file: str
        CIF文件路径
    is_crystal: bool
        是否为晶体图
        
    返回:
    ----
    Dict[str, Any]
        图特征字典
    """
    try:
        if is_crystal:
            # 创建晶体图转换器
            if atom_init_json is None:
                raise ValueError("原子初始化文件未加载")
            crystal_graph = CrystalGraphConverter(
                atom_init_json,
                max_num_nbr=12,
                radius=8.0,
                dmin=0.0,
                step=0.2
            )
            atom_fea, nbr_fea, nbr_fea_idx, num_atoms = crystal_graph.cif_to_graph(cif_file)
            
            return {
                'atom_fea': atom_fea,
                'nbr_fea': nbr_fea,
                'nbr_fea_idx': nbr_fea_idx,
                'num_atoms': num_atoms
            }
        else:
            # 创建分子图转换器 - 使用与晶体图相同的参数以保证维度匹配
            if atom_init_json is None:
                raise ValueError("原子初始化文件未加载")
            molecule_graph = MoleculeGraphConverter(
                atom_init_json,
                max_num_nbr=12,
                radius=8.0,  # 与晶体图使用相同的半径
                dmin=0.0,    # 与晶体图使用相同的最小距离
                step=0.2     # 与晶体图使用相同的步长
            )
            atom_fea, nbr_fea, nbr_fea_idx, num_atoms = molecule_graph.cif_to_graph(cif_file)
            
            return {
                'atom_fea': atom_fea,
                'nbr_fea': nbr_fea,
                'nbr_fea_idx': nbr_fea_idx,
                'num_atoms': num_atoms
            }
    except Exception as e:
        logger.error(f"图特征提取失败: {str(e)}")
        raise

@app.route('/')
def index():
    """主页"""
    return render_template('index_new.html')

@app.route('/predict', methods=['POST'])
def predict():
    """
    预测吸附能
    
    请求参数:
    - crystal_cif: 晶体CIF文件
    - molecule_cif: 分子CIF文件
    - miller_h: Miller指数h
    - miller_k: Miller指数k
    - miller_l: Miller指数l
    """
    try:
        # 检查模型是否已加载
        if model is None:
            return jsonify({
                'success': False,
                'error': '模型未加载，请检查模型文件'
            }), 500
        
        # 检查文件
        if 'crystal_cif' not in request.files or 'molecule_cif' not in request.files:
            return jsonify({
                'success': False,
                'error': '缺少必需的文件'
            }), 400
        
        crystal_file = request.files['crystal_cif']
        molecule_file = request.files['molecule_cif']
        
        # 检查文件名
        if crystal_file.filename == '' or molecule_file.filename == '':
            return jsonify({
                'success': False,
                'error': '未选择文件'
            }), 400
        
        # 检查文件扩展名
        if not (allowed_file(crystal_file.filename) and allowed_file(molecule_file.filename)):
            return jsonify({
                'success': False,
                'error': '文件格式不支持，请上传CIF文件'
            }), 400
        
        # 获取Miller指数
        try:
            miller_h = int(request.form.get('miller_h', 0))
            miller_k = int(request.form.get('miller_k', 0))
            miller_l = int(request.form.get('miller_l', 1))
        except ValueError:
            return jsonify({
                'success': False,
                'error': 'Miller指数必须是整数'
            }), 400
        
        # 保存上传的文件
        crystal_filename = secure_filename(crystal_file.filename)
        molecule_filename = secure_filename(molecule_file.filename)
        
        crystal_path = os.path.join(app.config['UPLOAD_FOLDER'], crystal_filename)
        molecule_path = os.path.join(app.config['UPLOAD_FOLDER'], molecule_filename)
        
        os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
        crystal_file.save(crystal_path)
        molecule_file.save(molecule_path)
        
        logger.info(f"文件上传成功: {crystal_filename}, {molecule_filename}")
        
        # 提取图特征
        logger.info("提取晶体图特征...")
        crystal_features = cif_to_graph_features(crystal_path, is_crystal=True)
        
        logger.info("提取分子图特征...")
        molecule_features = cif_to_graph_features(molecule_path, is_crystal=False)
        
        # 准备输入数据（不添加批次维度，模型期望单样本输入）
        crystal_atom_fea = crystal_features['atom_fea'].to(device)
        crystal_nbr_fea = crystal_features['nbr_fea'].to(device)
        crystal_nbr_idx = crystal_features['nbr_fea_idx'].to(device)
        crystal_atom_idx = [torch.arange(crystal_features['num_atoms']).to(device)]
        
        molecule_atom_fea = molecule_features['atom_fea'].to(device)
        molecule_nbr_fea = molecule_features['nbr_fea'].to(device)
        molecule_nbr_idx = molecule_features['nbr_fea_idx'].to(device)
        molecule_atom_idx = [torch.arange(molecule_features['num_atoms']).to(device)]
        
        surface_features = torch.tensor([[miller_h, miller_k, miller_l]], 
                                       dtype=torch.float32).to(device)
        
        # 预测
        logger.info("开始预测...")
        with torch.no_grad():
            prediction = model(
                crystal_atom_fea=crystal_atom_fea,
                crystal_nbr_fea=crystal_nbr_fea,
                crystal_nbr_idx=crystal_nbr_idx,
                crystal_atom_idx=crystal_atom_idx,
                molecule_atom_fea=molecule_atom_fea,
                molecule_nbr_fea=molecule_nbr_fea,
                molecule_nbr_idx=molecule_nbr_idx,
                molecule_atom_idx=molecule_atom_idx,
                surface_features=surface_features
            )
        
        adsorption_energy = prediction.item()
        
        logger.info(f"预测完成，吸附能: {adsorption_energy:.4f} eV")
        
        # 清理临时文件
        try:
            os.remove(crystal_path)
            os.remove(molecule_path)
        except:
            pass
        
        # 返回结果
        return jsonify({
            'success': True,
            'adsorption_energy': adsorption_energy,
            'miller_indices': [miller_h, miller_k, miller_l],
            'crystal_file': crystal_filename,
            'molecule_file': molecule_filename
        })
        
    except Exception as e:
        logger.error(f"预测失败: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/health')
def health():
    """健康检查"""
    return jsonify({
        'status': 'ok',
        'model_loaded': model is not None,
        'device': str(device) if device else 'unknown'
    })

if __name__ == '__main__':
    # 确保上传目录存在
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    
    # 加载模型
    logger.info("正在加载模型...")
    if load_model():
        logger.info("模型加载成功，启动Web服务...")
        app.run(host='0.0.0.0', port=5000, debug=True)
    else:
        logger.error("模型加载失败，无法启动服务")
        sys.exit(1)
