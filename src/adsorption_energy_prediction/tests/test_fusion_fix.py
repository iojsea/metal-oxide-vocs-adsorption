import torch
import sys
sys.path.append('.')
from Morgan指纹Shap分析.models.adsorption_model import FusionNetwork

# 测试不同的配置
test_configs = [
    {'hidden_dim': 64, 'num_layers': 1},
    {'hidden_dim': 64, 'num_layers': 2},
    {'hidden_dim': 64, 'num_layers': 3}
]

# 模拟输入特征
crystal_fea = torch.randn(2, 92)  # 晶体特征
molecule_fea = torch.randn(2, 92)  # 分子特征
surface_fea = torch.randn(2, 3)  # 表面特征

print('测试 FusionNetwork 的不同配置:')
for config in test_configs:
    print(f'配置: hidden_dim={config["hidden_dim"]}, num_layers={config["num_layers"]}')
    
    # 创建网络
    fusion_net = FusionNetwork(
        crystal_fea_len=92,
        molecule_fea_len=92,
        surface_fea_len=3,
        hidden_dim=config['hidden_dim'],
        num_layers=config['num_layers']
    )
    
    # 检查网络结构
    print(f'  层数: {len(fusion_net.layers)}')
    print(f'  批归一化层数: {len(fusion_net.batch_norms)}')
    for i, layer in enumerate(fusion_net.layers):
        print(f'  层 {i}: {layer}')
    
    # 测试前向传播
    try:
        output = fusion_net(crystal_fea, molecule_fea, surface_fea)
        print(f'  输出形状: {output.shape}')
        print(f'  测试成功!')
    except Exception as e:
        print(f'  测试失败: {str(e)}')
        import traceback
        traceback.print_exc()