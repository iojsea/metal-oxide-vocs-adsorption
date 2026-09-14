"""
训练模块

该模块定义了模型训练、验证和测试的流程，
包括损失函数、优化器和学习率调度器。
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import logging
import time
import json
import os
from typing import Dict, List, Tuple, Optional, Any
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


class AdsorptionTrainer:
    """吸附能预测模型训练器"""
    
    def __init__(self, model: torch.nn.Module, config: Dict[str, Any]):
        """
        初始化训练器
        
        参数:
        ----
        model: torch.nn.Module
            要训练的模型
        config: Dict[str, Any]
            训练配置
        """
        self.model = model
        self.config = config
        
        # 设置设备
        device_str = config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')
        if device_str == 'auto':
            device_str = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device(device_str)
        self.model.to(self.device)
        
        # 设置优化器
        self.optimizer = self._create_optimizer()
        self.scheduler = self._create_scheduler()
        
        # 设置损失函数
        self.criterion = self._create_criterion()
        
        # 训练历史
        self.train_history = {
            'train_loss': [],
            'val_loss': [],
            'train_mae': [],
            'val_mae': [],
            'train_rmse': [],
            'val_rmse': [],
            'train_r2': [],
            'val_r2': [],
            'learning_rates': []
        }
        
        # 日志记录
        self.logger = logging.getLogger(__name__)
        
        # 最佳模型状态
        self.best_val_loss = float('inf')
        self.best_model_state = None
        
    def _create_optimizer(self) -> optim.Optimizer:
        """创建优化器"""
        optimizer_config = self.config.get('optimizer', {})
        optimizer_type = optimizer_config.get('type', 'Adam')
        lr = optimizer_config.get('lr', 1e-3)
        weight_decay = optimizer_config.get('weight_decay', 1e-5)
        
        if optimizer_type == 'Adam':
            return optim.Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        elif optimizer_type == 'AdamW':
            return optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        elif optimizer_type == 'SGD':
            momentum = optimizer_config.get('momentum', 0.9)
            return optim.SGD(self.model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
        else:
            raise ValueError(f"不支持的优化器类型: {optimizer_type}")
    
    def _create_scheduler(self) -> Optional[optim.lr_scheduler._LRScheduler]:
        """创建学习率调度器"""
        scheduler_config = self.config.get('scheduler', {})
        if not scheduler_config or scheduler_config.get('type') is None:
            return None
            
        scheduler_type = scheduler_config['type']
        
        if scheduler_type == 'StepLR':
            step_size = scheduler_config.get('step_size', 10)
            gamma = scheduler_config.get('gamma', 0.1)
            return optim.lr_scheduler.StepLR(self.optimizer, step_size=step_size, gamma=gamma)
        elif scheduler_type == 'ReduceLROnPlateau':
            patience = scheduler_config.get('patience', 5)
            factor = scheduler_config.get('factor', 0.5)
            return optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, patience=patience, factor=factor)
        elif scheduler_type == 'CosineAnnealingLR':
            T_max = scheduler_config.get('T_max', 50)
            eta_min = scheduler_config.get('eta_min', 1e-6)
            return optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=T_max, eta_min=eta_min)
        else:
            raise ValueError(f"不支持的学习率调度器类型: {scheduler_type}")
    
    def _create_criterion(self) -> nn.Module:
        """创建损失函数"""
        criterion_config = self.config.get('criterion', {})
        criterion_type = criterion_config.get('type', 'MSELoss')
        
        if criterion_type == 'MSELoss':
            return nn.MSELoss()
        elif criterion_type == 'L1Loss':
            return nn.L1Loss()
        elif criterion_type == 'SmoothL1Loss':
            return nn.SmoothL1Loss()
        else:
            raise ValueError(f"不支持的损失函数类型: {criterion_type}")
    
    def train_epoch(self, train_loader: DataLoader) -> Dict[str, float]:
        """
        训练一个epoch
        
        参数:
        ----
        train_loader: DataLoader
            训练数据加载器
            
        返回:
        ----
        Dict[str, float]
            训练指标
        """
        self.logger.info("开始train_epoch方法")
        self.model.train()
        
        total_loss = 0.0
        all_predictions = []
        all_targets = []
        
        # 获取进度条配置
        show_progress = self.config.get('show_progress', True)
        log_interval = self.config.get('log_interval', 10)
        
        self.logger.info(f"训练数据加载器长度: {len(train_loader)}")
        self.logger.info(f"批次大小: {train_loader.batch_size}")
        
        # 创建进度条或普通循环
        if show_progress:
            try:
                from tqdm import tqdm
                self.logger.info("使用tqdm进度条")
                batch_iterator = tqdm(enumerate(train_loader), total=len(train_loader), 
                                    desc="训练批次", unit="batch", leave=False)
            except ImportError:
                self.logger.info("未安装tqdm，使用普通循环")
                batch_iterator = enumerate(train_loader)
        else:
            self.logger.info("不显示进度条，使用普通循环")
            batch_iterator = enumerate(train_loader)
        
        self.logger.info("开始遍历训练数据加载器")
        for batch_idx, (features, targets) in batch_iterator:
            self.logger.info(f"开始处理批次 {batch_idx+1}/{len(train_loader)}")
            try:
                # 记录批次开始时间
                batch_start_time = time.time()
                
                self.logger.info(f"批次 {batch_idx+1} - 数据加载完成")
                self.logger.info(f"批次 {batch_idx+1} - features类型: {type(features)}")
                self.logger.info(f"批次 {batch_idx+1} - targets类型: {type(targets)}")
                
                # 将数据移到设备上
                self.logger.info(f"批次 {batch_idx+1} - 开始将数据移到设备: {self.device}")
                features = self._move_to_device(features)
                targets = targets.to(self.device)
                self.logger.info(f"批次 {batch_idx+1} - 数据移到设备完成")
                
                # 前向传播
                self.logger.info(f"批次 {batch_idx+1} - 开始前向传播")
                self.optimizer.zero_grad()
                self.logger.info(f"批次 {batch_idx+1} - 优化器梯度清零")
                predictions = self._forward_pass(features)
                self.logger.info(f"批次 {batch_idx+1} - 前向传播完成")
                self.logger.info(f"批次 {batch_idx+1} - 预测结果形状: {predictions.shape}")
                
                # 计算损失
                self.logger.info(f"批次 {batch_idx+1} - 开始计算损失")
                loss = self.criterion(predictions.squeeze(), targets)
                self.logger.info(f"批次 {batch_idx+1} - 损失计算完成，损失值: {loss.item()}")
                
                # 反向传播
                self.logger.info(f"批次 {batch_idx+1} - 开始反向传播")
                loss.backward()
                self.logger.info(f"批次 {batch_idx+1} - 反向传播完成")
                
                self.logger.info(f"批次 {batch_idx+1} - 开始优化器更新")
                self.optimizer.step()
                self.logger.info(f"批次 {batch_idx+1} - 优化器更新完成")
                
                # 记录指标
                self.logger.info(f"批次 {batch_idx+1} - 开始记录指标")
                total_loss += loss.item()
                all_predictions.extend(predictions.squeeze().detach().cpu().numpy())
                all_targets.extend(targets.detach().cpu().numpy())
                
                # 记录批次处理时间
                batch_end_time = time.time()
                batch_time = batch_end_time - batch_start_time
                self.logger.info(f"批次 {batch_idx+1} - 批次处理时间: {batch_time:.2f}秒")
                
                # 更新进度条或日志记录
                if show_progress and hasattr(batch_iterator, 'set_postfix'):
                    batch_iterator.set_postfix({
                        '损失': f"{loss.item():.4f}",
                        '平均损失': f"{total_loss/(batch_idx+1):.4f}",
                        '批次时间': f"{batch_time:.2f}s"
                    })
                elif batch_idx % log_interval == 0:
                    progress = (batch_idx + 1) / len(train_loader) * 100
                    self.logger.info(f"训练进度: {progress:.1f}% ({batch_idx+1}/{len(train_loader)}), "
                                   f"当前损失: {loss.item():.6f}, 平均损失: {total_loss/(batch_idx+1):.6f}, "
                                   f"批次时间: {batch_time:.2f}s")
                                    
                self.logger.info(f"批次 {batch_idx+1} 处理完成")
            except Exception as e:
                self.logger.error(f"批次 {batch_idx+1} 处理失败: {str(e)}")
                import traceback
                traceback.print_exc()  # 打印完整的堆栈跟踪
                # 继续处理下一个批次
        
        self.logger.info("所有批次处理完成")
        # 计算epoch指标
        self.logger.info("开始计算epoch指标")
        avg_loss = total_loss / len(train_loader)
        mae = mean_absolute_error(all_targets, all_predictions)
        rmse = np.sqrt(mean_squared_error(all_targets, all_predictions))
        r2 = r2_score(all_targets, all_predictions)
        
        return {
            'loss': avg_loss,
            'mae': mae,
            'rmse': rmse,
            'r2': r2
        }
    
    def validate_epoch(self, val_loader: DataLoader) -> Dict[str, float]:
        """
        验证一个epoch
        
        参数:
        ----
        val_loader: DataLoader
            验证数据加载器
            
        返回:
        ----
        Dict[str, float]
            验证指标
        """
        self.logger.info("开始validate_epoch方法")
        self.model.eval()
        
        total_loss = 0.0
        all_predictions = []
        all_targets = []
        
        # 获取进度条配置
        show_progress = self.config.get('show_progress', True)
        log_interval = self.config.get('log_interval', 10)
        
        self.logger.info(f"验证数据加载器长度: {len(val_loader)}")
        self.logger.info(f"批次大小: {val_loader.batch_size}")
        
        # 创建进度条或普通循环
        if show_progress:
            try:
                from tqdm import tqdm
                self.logger.info("使用tqdm进度条")
                batch_iterator = tqdm(enumerate(val_loader), total=len(val_loader), 
                                    desc="验证批次", unit="batch", leave=False)
            except ImportError:
                self.logger.info("未安装tqdm，使用普通循环")
                batch_iterator = enumerate(val_loader)
        else:
            self.logger.info("不显示进度条，使用普通循环")
            batch_iterator = enumerate(val_loader)
        
        self.logger.info("开始遍历验证数据加载器")
        with torch.no_grad():
            for batch_idx, (features, targets) in batch_iterator:
                self.logger.info(f"开始处理验证批次 {batch_idx+1}/{len(val_loader)}")
                try:
                    # 记录批次开始时间
                    batch_start_time = time.time()
                    
                    self.logger.info(f"验证批次 {batch_idx+1} - 数据加载完成")
                    self.logger.info(f"验证批次 {batch_idx+1} - features类型: {type(features)}")
                    self.logger.info(f"验证批次 {batch_idx+1} - targets类型: {type(targets)}")
                    
                    # 将数据移到设备上
                    self.logger.info(f"验证批次 {batch_idx+1} - 开始将数据移到设备: {self.device}")
                    features = self._move_to_device(features)
                    targets = targets.to(self.device)
                    self.logger.info(f"验证批次 {batch_idx+1} - 数据移到设备完成")
                    
                    # 前向传播
                    self.logger.info(f"验证批次 {batch_idx+1} - 开始前向传播")
                    predictions = self._forward_pass(features)
                    self.logger.info(f"验证批次 {batch_idx+1} - 前向传播完成")
                    self.logger.info(f"验证批次 {batch_idx+1} - 预测结果形状: {predictions.shape}")
                    
                    # 计算损失
                    self.logger.info(f"验证批次 {batch_idx+1} - 开始计算损失")
                    loss = self.criterion(predictions.squeeze(), targets)
                    self.logger.info(f"验证批次 {batch_idx+1} - 损失计算完成，损失值: {loss.item()}")
                    
                    # 记录指标
                    self.logger.info(f"验证批次 {batch_idx+1} - 开始记录指标")
                    total_loss += loss.item()
                    all_predictions.extend(predictions.squeeze().cpu().numpy())
                    all_targets.extend(targets.cpu().numpy())
                    
                    # 记录批次处理时间
                    batch_end_time = time.time()
                    batch_time = batch_end_time - batch_start_time
                    self.logger.info(f"验证批次 {batch_idx+1} - 批次处理时间: {batch_time:.2f}秒")
                    
                    # 更新进度条或日志记录
                    if show_progress and hasattr(batch_iterator, 'set_postfix'):
                        batch_iterator.set_postfix({
                            '损失': f"{loss.item():.4f}",
                            '平均损失': f"{total_loss/(batch_idx+1):.4f}",
                            '批次时间': f"{batch_time:.2f}s"
                        })
                    elif batch_idx % log_interval == 0:
                        progress = (batch_idx + 1) / len(val_loader) * 100
                        self.logger.info(f"验证进度: {progress:.1f}% ({batch_idx+1}/{len(val_loader)}), "
                                      f"当前损失: {loss.item():.6f}, 平均损失: {total_loss/(batch_idx+1):.6f}, "
                                      f"批次时间: {batch_time:.2f}s")
                    
                    self.logger.info(f"验证批次 {batch_idx+1} 处理完成")
                except Exception as e:
                    self.logger.error(f"验证批次 {batch_idx+1} 处理失败: {str(e)}")
                    import traceback
                    traceback.print_exc()  # 打印完整的堆栈跟踪
                    # 继续处理下一个批次
        
        self.logger.info("所有验证批次处理完成")
        # 计算epoch指标
        self.logger.info("开始计算验证epoch指标")
        avg_loss = total_loss / len(val_loader)
        all_predictions = np.array(all_predictions)
        all_targets = np.array(all_targets)
        
        mae = mean_absolute_error(all_targets, all_predictions)
        rmse = np.sqrt(mean_squared_error(all_targets, all_predictions))
        r2 = r2_score(all_targets, all_predictions)
        
        self.logger.info(f"验证epoch指标计算完成: 损失={avg_loss:.6f}, MAE={mae:.6f}, RMSE={rmse:.6f}, R²={r2:.6f}")
        
        return {
            'loss': avg_loss,
            'mae': mae,
            'rmse': rmse,
            'r2': r2
        }
    
    def _move_to_device(self, features: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """将特征数据移到设备上"""
        device_features = {}
        for key, value in features.items():
            if isinstance(value, torch.Tensor):
                device_features[key] = value.to(self.device)
            elif isinstance(value, list) and all(isinstance(v, torch.Tensor) for v in value):
                device_features[key] = [v.to(self.device) for v in value]
            else:
                device_features[key] = value
        return device_features
    
    def _forward_pass(self, features: Dict[str, torch.Tensor]) -> torch.Tensor:
        """前向传播"""
        return self.model(
            crystal_atom_fea=features['crystal_atom_fea'],
            crystal_nbr_fea=features['crystal_nbr_fea'],
            crystal_nbr_idx=features['crystal_nbr_fea_idx'],
            crystal_atom_idx=features['crystal_atom_idx'],
            molecule_atom_fea=features['molecule_atom_fea'],
            molecule_nbr_fea=features['molecule_nbr_fea'],
            molecule_nbr_idx=features['molecule_nbr_fea_idx'],
            molecule_atom_idx=features['molecule_atom_idx'],
            surface_features=features['surface_features']
        )
    
    def train(self, train_loader: DataLoader, val_loader: DataLoader, 
              num_epochs: int, save_dir: str = "checkpoints") -> Dict[str, List[float]]:
        """
        训练模型
        
        参数:
        ----
        train_loader: DataLoader
            训练数据加载器
        val_loader: DataLoader
            验证数据加载器
        num_epochs: int
            训练轮数
        save_dir: str
            模型保存目录
            
        返回:
        ----
        Dict[str, List[float]]
            训练历史
        """
        self.logger.info("开始train方法")
        
        # 创建保存目录
        self.logger.info(f"创建保存目录: {save_dir}")
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        self.logger.info(f"保存目录创建完成: {save_dir}")
        
        self.logger.info(f"开始训练，共 {num_epochs} 个epoch")
        self.logger.info(f"使用设备: {self.device}")
        
        start_time = time.time()
        
        for epoch in range(num_epochs):
            self.logger.info(f"\n开始处理epoch {epoch + 1}/{num_epochs}")
            epoch_start_time = time.time()
            self.logger.info(f"Epoch {epoch + 1}/{num_epochs}")
            
            # 训练
            self.logger.info(f"调用train_epoch方法处理epoch {epoch+1}")
            train_metrics = self.train_epoch(train_loader)
            self.logger.info(f"train_epoch方法处理完成，结果: {train_metrics}")
            
            # 验证
            self.logger.info(f"调用validate_epoch方法处理epoch {epoch+1}")
            val_metrics = self.validate_epoch(val_loader)
            self.logger.info(f"validate_epoch方法处理完成，结果: {val_metrics}")
            
            # 计算本epoch用时
            epoch_end_time = time.time()
            epoch_time = epoch_end_time - epoch_start_time
            
            # 更新学习率
            self.logger.info("更新学习率")
            if self.scheduler is not None:
                if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_metrics['loss'])
                else:
                    self.scheduler.step()
                current_lr = self.optimizer.param_groups[0]['lr']
            else:
                current_lr = self.config.get('optimizer', {}).get('lr', 1e-3)
            self.logger.info(f"当前学习率: {current_lr:.2e}")
            
            # 记录历史
            self.logger.info("记录训练历史")
            self.train_history['train_loss'].append(train_metrics['loss'])
            self.train_history['val_loss'].append(val_metrics['loss'])
            self.train_history['train_mae'].append(train_metrics['mae'])
            self.train_history['val_mae'].append(val_metrics['mae'])
            self.train_history['train_rmse'].append(train_metrics['rmse'])
            self.train_history['val_rmse'].append(val_metrics['rmse'])
            self.train_history['train_r2'].append(train_metrics['r2'])
            self.train_history['val_r2'].append(val_metrics['r2'])
            self.train_history['learning_rates'].append(current_lr)
            
            # 日志记录
            self.logger.info(f"训练 - 损失: {train_metrics['loss']:.6f}, MAE: {train_metrics['mae']:.6f}, RMSE: {train_metrics['rmse']:.6f}, R²: {train_metrics['r2']:.6f}")
            self.logger.info(f"验证 - 损失: {val_metrics['loss']:.6f}, MAE: {val_metrics['mae']:.6f}, RMSE: {val_metrics['rmse']:.6f}, R²: {val_metrics['r2']:.6f}")
            
            # 显示训练进度百分比 - 更详细的进度显示
            progress = (epoch + 1) / num_epochs * 100
            
            # 计算预计剩余时间（仅在第一个epoch之后）
            if epoch > 0:
                # 计算平均每个epoch的时间
                avg_epoch_time = (time.time() - start_time) / (epoch + 1)
                eta_seconds = avg_epoch_time * (num_epochs - epoch - 1)
                eta_minutes = eta_seconds / 60
                self.logger.info(f"训练进度: {progress:.1f}% ({epoch + 1}/{num_epochs}) - 预计剩余时间: {eta_minutes:.1f}分钟")
            else:
                self.logger.info(f"训练进度: {progress:.1f}% ({epoch + 1}/{num_epochs})")
            self.logger.info(f"本epoch用时: {epoch_time:.1f}秒")
            
            # 添加进度条样式显示
            bar_length = 30
            filled_length = int(bar_length * (epoch + 1) // num_epochs)
            bar = '█' * filled_length + '-' * (bar_length - filled_length)
            self.logger.info(f"进度条: |{bar}| {progress:.1f}% 完成")
            
            # 保存最佳模型
            if val_metrics['loss'] < self.best_val_loss:
                self.logger.info("发现更佳模型，更新最佳验证损失")
                self.best_val_loss = val_metrics['loss']
                self.best_model_state = self.model.state_dict().copy()
                
                # 保存模型
                self.logger.info("准备保存最佳模型")
                checkpoint = {
                    'epoch': epoch + 1,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'best_val_loss': self.best_val_loss,
                    'config': self.config,
                    'train_history': self.train_history
                }
                
                torch.save(checkpoint, os.path.join(save_dir, 'best_model.pt'))
                self.logger.info("保存最佳模型完成")
            
            # 定期保存检查点
            if (epoch + 1) % self.config.get('checkpoint_interval', 10) == 0:
                self.logger.info(f"定期保存检查点，epoch {epoch+1}")
                checkpoint = {
                    'epoch': epoch + 1,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'train_history': self.train_history,
                    'config': self.config
                }
                torch.save(checkpoint, os.path.join(save_dir, f'checkpoint_epoch_{epoch + 1}.pt'))
                self.logger.info(f"检查点保存完成: checkpoint_epoch_{epoch + 1}.pt")
            
            self.logger.info(f"epoch {epoch + 1} 处理完成")
        
        # 训练结束
        self.logger.info("所有epoch处理完成，训练结束")
        end_time = time.time()
        total_time = end_time - start_time
        
        self.logger.info(f"\n训练完成! 总用时: {total_time:.2f} 秒")
        self.logger.info(f"最佳验证损失: {self.best_val_loss:.6f}")
        
        # 保存训练历史
        self.logger.info("保存训练历史")
        with open(os.path.join(save_dir, 'train_history.json'), 'w') as f:
            json.dump(self.train_history, f, indent=2)
        self.logger.info("训练历史保存完成")
        
        return self.train_history
    
    def plot_training_history(self, save_path: str = "training_history.png"):
        """
        绘制训练历史图表
        
        参数:
        ----
        save_path: str
            图表保存路径
        """
        # 设置中文字体支持
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 损失曲线
        axes[0, 0].plot(self.train_history['train_loss'], label='训练损失')
        axes[0, 0].plot(self.train_history['val_loss'], label='验证损失')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('损失')
        axes[0, 0].set_title('损失曲线')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # MAE曲线
        axes[0, 1].plot(self.train_history['train_mae'], label='训练MAE')
        axes[0, 1].plot(self.train_history['val_mae'], label='验证MAE')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('MAE (eV)')
        axes[0, 1].set_title('平均绝对误差')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # RMSE曲线
        axes[1, 0].plot(self.train_history['train_rmse'], label='训练RMSE')
        axes[1, 0].plot(self.train_history['val_rmse'], label='验证RMSE')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('RMSE (eV)')
        axes[1, 0].set_title('均方根误差')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        
        # R²曲线
        axes[1, 1].plot(self.train_history['train_r2'], label='训练R²')
        axes[1, 1].plot(self.train_history['val_r2'], label='验证R²')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('R²')
        axes[1, 1].set_title('决定系数')
        axes[1, 1].legend()
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        self.logger.info(f"训练历史图表已保存到: {save_path}")


def create_trainer(model: torch.nn.Module, config: Dict[str, Any]) -> AdsorptionTrainer:
    """
    根据配置创建训练器
    
    参数:
    ----
    model: torch.nn.Module
        要训练的模型
    config: Dict[str, Any]
        训练配置
        
    返回:
    ----
    AdsorptionTrainer
        训练器
    """
    return AdsorptionTrainer(model, config)


if __name__ == "__main__":
    """测试训练器"""
    import sys
    
    # 添加项目路径
    sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    
    from Morgan指纹Shap分析.models.adsorption_model import AdsorptionEnergyPredictor
    from Morgan指纹Shap分析.data.dataset import AdsorptionDataModule
    
    # 设置日志
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # 测试配置
    config = {
        'data_file': 'src/adsorption_energy_prediction/data/adsorption_data.json',
        'crystal_graph_dir': 'test_output/crystal_graphs',
        'molecule_graph_dir': 'test_output/molecule_graphs',
        'batch_size': 4,
        'num_workers': 0,
        'train_ratio': 0.8,
        'val_ratio': 0.1,
        'num_epochs': 2,  # 测试用，只训练2个epoch
        'device': 'cpu',  # 测试用，使用CPU
        'optimizer': {
            'type': 'Adam',
            'lr': 1e-3,
            'weight_decay': 1e-5
        },
        'scheduler': {
            'type': 'StepLR',
            'step_size': 10,
            'gamma': 0.1
        },
        'criterion': {
            'type': 'MSELoss'
        },
        'log_interval': 1,
        'checkpoint_interval': 1
    }
    
    try:
        # 创建模型
        model = AdsorptionEnergyPredictor(
            atom_fea_len=92,  # 根据实际数据调整
            nbr_fea_len=16,
            crystal_nbr_fea_len=41,  # 晶体邻居特征维度
            molecule_nbr_fea_len=41,  # 分子邻居特征维度
            crystal_conv_num=2,
            molecule_conv_num=2,
            fusion_hidden_dim=128,
            fusion_num_layers=2,
            drop_prob=0.0
        )
        
        # 创建数据模块
        data_module = AdsorptionDataModule(
            data_file=config['data_file'],
            crystal_graph_dir=config['crystal_graph_dir'],
            molecule_graph_dir=config['molecule_graph_dir'],
            batch_size=config['batch_size'],
            num_workers=config['num_workers'],
            train_ratio=config['train_ratio'],
            val_ratio=config['val_ratio']
        )
        data_module.setup()
        
        # 创建训练器
        trainer = create_trainer(model, config)
        
        # 获取数据加载器
        train_loader = data_module.train_dataloader()
        val_loader = data_module.val_dataloader()
        
        # 开始训练
        history = trainer.train(train_loader, val_loader, config['num_epochs'])
        
        print("训练测试完成!")
        
    except Exception as e:
        print(f"训练器测试失败: {str(e)}")
        import traceback
        traceback.print_exc()