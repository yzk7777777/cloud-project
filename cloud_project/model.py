import torch
import torch.nn as nn
import torch.nn.functional as F
# Removed Wav2Vec2Model import as it's now handled in preprocessing
import sys
import os

# =============================================================================
# 确保能导入 UniTalker 的模块
# Ensure UniTalker modules are importable
# =============================================================================
# 在 cloud_project 根目录下，UniTalker-main 位于上一级目录
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../UniTalker-main')))
try:
    from models.unitalker_decoder import UniTalkerDecoderTCN
except ImportError:
    print("Warning: Could not import UniTalker modules. Ensure the path is correct.")

# =============================================================================
# 确保能导入 GaussianTalker 的模块 (canonical_tri_plane, Spatial_Audio_Attention_Module)
# =============================================================================
# 由于 model.py 就在 cloud_project (GaussianTalker) 根目录下，可以直接引用
_gt_root = os.path.dirname(os.path.abspath(__file__))
_GT_AVAILABLE = False

try:
    import importlib.util

    def _load_module_from_file(module_name, file_path):
        """从指定文件路径加载模块，绕过 __init__.py"""
        spec = importlib.util.spec_from_file_location(module_name, file_path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = mod
        spec.loader.exec_module(mod)
        return mod

    # 加载关键组件
    _tf_dir = os.path.join(_gt_root, 'scene', 'transformer')
    _tri_plane_path = os.path.join(_gt_root, 'scene', 'canonical_tri_plane.py')

    if os.path.exists(_tf_dir):
        _load_module_from_file('scene.transformer.scale_dot_product_attention', os.path.join(_tf_dir, 'scale_dot_product_attention.py'))
        _load_module_from_file('scene.transformer.multi_head_attention', os.path.join(_tf_dir, 'multi_head_attention.py'))
        _load_module_from_file('scene.transformer.layer_norm', os.path.join(_tf_dir, 'layer_norm.py'))
        _load_module_from_file('scene.transformer.position_wise_feed_forward', os.path.join(_tf_dir, 'position_wise_feed_forward.py'))
        _transformer_mod = _load_module_from_file('scene.transformer.transformer', os.path.join(_tf_dir, 'transformer.py'))
        Spatial_Audio_Attention_Module = _transformer_mod.Spatial_Audio_Attention_Module
        
        _load_module_from_file('scene.hexplane', os.path.join(_gt_root, 'scene', 'hexplane.py'))
    _tri_plane_mod = _load_module_from_file('scene.canonical_tri_plane', _tri_plane_path)
    canonical_tri_plane = _tri_plane_mod.canonical_tri_plane
    
    # ---- Step 4: 加载 deformation (即我们的 3DGS 解码器) ----
    _deform_mod = _load_module_from_file('scene.deformation', os.path.join(_gt_root, 'scene', 'deformation.py'))
    deform_network = _deform_mod.deform_network

    _GT_AVAILABLE = True
    print("[OK] GaussianTalker & Deformation modules loaded successfully.")

except Exception as e:
    print(f"Warning: Could not import GaussianTalker modules: {e}")
    _GT_AVAILABLE = False


# =============================================================================
# CrossAttentionFusion — 音素-音频交叉注意力融合模块
# =============================================================================
class CrossAttentionFusion(nn.Module):
    def __init__(self, embed_dim=768, phoneme_dim=256, num_heads=8):
        super().__init__()
        self.k_proj = nn.Linear(phoneme_dim, embed_dim)
        self.v_proj = nn.Linear(phoneme_dim, embed_dim)
        self.cross_attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True)

    def forward(self, audio_features, phoneme_features):
        k = self.k_proj(phoneme_features)
        v = self.v_proj(phoneme_features)
        fused, _ = self.cross_attn(query=audio_features, key=k, value=v)
        return fused

# =============================================================================
# GaussianTalkerAdapter — 防过拟合瓶颈适配器
# =============================================================================
class GaussianTalkerAdapter(nn.Module):
    def __init__(self, in_dim=256, out_dim=32, dropout_p=0.5):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, 128)
        self.bn1 = nn.BatchNorm1d(128)
        self.relu1 = nn.ReLU()
        self.dropout = nn.Dropout(p=dropout_p)
        self.fc2 = nn.Linear(128, 64)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(64, out_dim)
    
    def forward(self, x):
        B, T, _ = x.shape
        h = self.fc1(x).reshape(B * T, 128)
        h = self.bn1(h).reshape(B, T, 128)
        h = self.relu1(h)
        h = self.dropout(h)
        h = self.fc2(h)
        h = self.relu2(h)
        return self.fc3(h)

# =============================================================================
# GaussianTalkerHead — 3DGS 空间形变预测封装头
# =============================================================================
class GaussianTalkerHead(nn.Module):
    """
    GaussianTalker 核心驱动头：
    将 TCN 的 256 维时序特征通过瓶颈适配器压缩后，直接调用重构后的 
    scene.deformation.deform_network 进行 3DGS 偏移量预测。
    """
    def __init__(self, adapter_in_dim=256, adapter_out_dim=32, d_model=64):
        super().__init__()
        # 组件 1: 防过拟合瓶颈适配器 (256 → 32)
        self.adapter = GaussianTalkerAdapter(in_dim=adapter_in_dim, out_dim=adapter_out_dim)
        
        # 组件 2: 音频特征投影层 (32 → d_model/64)
        self.audio_proj = nn.Linear(adapter_out_dim, d_model)
        
        # 组件 3: 复用 GaussianTalker 官方提供的解码器网络
        # 注意：这里需要传入一个符合要求的 args Namespace
        from argparse import Namespace
        _args = Namespace(
            d_model=d_model, n_head=4, n_layer=2, ffn_hidden=d_model*2, drop_prob=0.1,
            bounds=1.6, kplanes_config={'grid_dimensions': 2, 'input_coordinate_dim': 3, 'output_coordinate_dim': 32, 'resolution': [64,64,64]},
            multires=[1, 2], only_infer=True, train_tri_plane=False, 
            net_width=64, defor_depth=4, posebase_pe=10, scale_rotation_pe=2, opacity_pe=2, grid_pe=0,
            no_grid=False, no_dx=False, no_ds=False, no_dr=False, no_do=True, no_dshs=True, apply_rotation=False, static_mlp=False, empty_voxel=False
        )
        self.decoder_net = deform_network(_args)
    
    def forward(self, dynamic_features, pts_canonical=None):
        """
        前向传播：
        1. TCN 特征 (B, T, 256) -> Adapter -> (B, T, 32)
        2. 投影到 d_model -> (B, T, 64)
        3. 遍历时间轴，调用 decoder_net 预测 3DGS 偏移
        """
        B, T, _ = dynamic_features.shape
        device = dynamic_features.device
        
        # 处理适配器与投影
        adapted = self.adapter(dynamic_features) # (B, T, 32)
        audio_tokens = self.audio_proj(adapted)  # (B, T, 64)
        
        dx_list, ds_list, dr_list = [], [], []
        
        # 逐帧解码 (保持与 GaussianTalker 推理逻辑一致)
        for t in range(T):
            # 将 (B, 64) 处理为 decoder 期望的 (B, 1, 64) 格式作为 precomputed_features
            precomputed = audio_tokens[:, t, :].unsqueeze(1) 
            
            # 调用重构后的官方解码器
            # 其 forward 签名: forward(point, scales, rotations, opacity, shs, audio_features, eye_features, cam_features, precomputed_features)
            # 对于 LipSync，我们主要关注 point_canonical 的偏移
            # 这里给 decoder 传入 precomputed_features，让其跳过内部的 DeepSpeech 处理
            res = self.decoder_net(
                point=pts_canonical if pts_canonical is not None else torch.randn(1, 1024, 3, device=device),
                precomputed_features=precomputed
            )
            
            # decoder_net 返回: means3D, scales, rotations, opacity, shs, attention
            dx_list.append(res[0].unsqueeze(1)) # dx (B, 1, N, 3)
            ds_list.append(res[1].unsqueeze(1)) # ds (B, 1, N, 3)
            dr_list.append(res[2].unsqueeze(1)) # dr (B, 1, N, 4)
            
        return {
            "dx": torch.cat(dx_list, dim=1),
            "ds": torch.cat(ds_list, dim=1),
            "dr": torch.cat(dr_list, dim=1)
        }

# =============================================================================
# ChineseAudioDrivenModel — 中英双语音频驱动模型 (主干网络)
# =============================================================================
class ChineseAudioDrivenModel(nn.Module):
    def __init__(self, tcn_args=None):
        super().__init__()
        # Audio encoder is now handled outside the model (preprocessing)
            
        self.phoneme_embedding = nn.Embedding(100, 128)
        self.tone_embedding = nn.Embedding(5, 128)
        self.fusion = CrossAttentionFusion(embed_dim=768, phoneme_dim=256, num_heads=8)
        
        if tcn_args is None:
            class DummyArgs:
                identity_num = 1
                decoder_dimension = 256
                audio_encoder_feature_dim = 768
                interpolate_pos = 0
            tcn_args = DummyArgs()
            
        self.tcn = UniTalkerDecoderTCN(tcn_args)
        
        out_head_dict = {}
        out_head_dict['flame_51'] = nn.Sequential(nn.Linear(256, 512), nn.ReLU(), nn.Linear(512, 51))
        out_head_dict['vertices_413'] = nn.Sequential(nn.Linear(256, 512), nn.ReLU(), nn.Linear(512, 413))
        
        if _GT_AVAILABLE:
            out_head_dict['gaussiantalker'] = GaussianTalkerHead()
        
        self.out_heads = nn.ModuleDict(out_head_dict)

    def forward(self, audio_features, phoneme_seq, tone_seq, style_idx=None, annot_type='flame_51', pts_canonical=None):
        """
        Modified forward:
        audio_features: (B, T, 768) - Pre-aligned features from preprocessing
        phoneme_seq: (B, T)
        tone_seq: (B, T)
        """
            
        phoneme_features = torch.cat([self.phoneme_embedding(phoneme_seq), self.tone_embedding(tone_seq)], dim=-1)
        fused_features = self.fusion(audio_features, phoneme_features)
        dynamic_features = self.tcn(fused_features, style_idx=style_idx)
        
        if annot_type == 'gaussiantalker':
            return self.out_heads[annot_type](dynamic_features, pts_canonical)
        else:
            return self.out_heads[annot_type](dynamic_features)
