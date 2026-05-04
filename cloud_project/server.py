import asyncio
import json
import sys
import os
import time
import base64
import math
import io

import torch
import numpy as np
import cv2
from fastapi import FastAPI, WebSocket
from fastapi.staticfiles import StaticFiles
import uvicorn
import edge_tts
import librosa
from preprocess_inference import prepare_inference_features


# ─── Path Setup: GaussianTalker ──────────────────────────────
# 由于 server.py 就在项目根目录下，直接添加当前目录
GAUSSIAN_TALKER_ROOT = os.path.dirname(os.path.abspath(__file__))
if GAUSSIAN_TALKER_ROOT not in sys.path:
    sys.path.insert(0, GAUSSIAN_TALKER_ROOT)

# ─── Conditional Import: CUDA Gaussian Renderer ─────────────
GAUSSIANS_AVAILABLE = False
try:
    from diff_gaussian_rasterization import (
        GaussianRasterizationSettings,
        GaussianRasterizer,
    )
    from gaussian_renderer import GaussianModel
    GAUSSIANS_AVAILABLE = True
    print("[Init] ✓ diff_gaussian_rasterization loaded")
except ImportError as e:
    print(f"[Init] ✗ CUDA Gaussian renderer not available: {e}")
    print("[Init]   Server will run in FALLBACK mode")

# ─── Import LipSync Model ────────────────────────────────────
try:
    from model import ChineseAudioDrivenModel
    LIPSYNC_AVAILABLE = True
except ImportError:
    LIPSYNC_AVAILABLE = False
    print("[Init] ✗ ChineseAudioDrivenModel not found")


# ═══════════════════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════════════════

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
RENDER_WIDTH = 512
RENDER_HEIGHT = 512
RENDER_FPS = 25
JPEG_QUALITY = 85
FRAME_INTERVAL = 1.0 / RENDER_FPS

# 云端项目内的模型和数据路径
LIPSYNC_MODEL_PATH = os.path.join(GAUSSIAN_TALKER_ROOT, 'models', 'stage2', 'model_final.pt')
GAUSSIAN_PLY_PATH = os.path.join(GAUSSIAN_TALKER_ROOT, 'media', '306', 'point_cloud.ply')

app = FastAPI(title="Chinese Virtual Human - 3DGS Streaming Server")


# ═══════════════════════════════════════════════════════════════
# Startup: Load Models
# ═══════════════════════════════════════════════════════════════

lipsync_model = None
if LIPSYNC_AVAILABLE:
    lipsync_model = ChineseAudioDrivenModel()
    if os.path.exists(LIPSYNC_MODEL_PATH):
        print(f"[Init] Loading LipSync weights: {LIPSYNC_MODEL_PATH}")
        lipsync_model.load_state_dict(torch.load(LIPSYNC_MODEL_PATH, map_location=DEVICE))
    lipsync_model.to(DEVICE).eval()

gaussians = None
def init_gaussian_renderer():
    global gaussians
    if not GAUSSIANS_AVAILABLE: return
    if not os.path.exists(GAUSSIAN_PLY_PATH): return

    from argparse import Namespace
    args = Namespace(
        sh_degree=3, source_path="", model_path="", images="images", resolution=-1, 
        white_background=True, data_device="cuda", eval=True, render_process=False, 
        add_points=False, extension=".png", llffhold=8, net_width=64, timebase_pe=4, 
        defor_depth=1, posebase_pe=10, scale_rotation_pe=2, opacity_pe=2, 
        timenet_width=64, timenet_output=32, bounds=1.6, 
        kplanes_config={'grid_dimensions': 2, 'input_coordinate_dim': 4, 'output_coordinate_dim': 32, 'resolution': [64, 64, 64, 25]},
        multires=[1, 2, 4, 8], no_dx=False, no_grid=False, no_ds=False, no_dr=False, 
        no_do=True, no_dshs=True, empty_voxel=False, grid_pe=0, static_mlp=False, 
        apply_rotation=False, only_infer=True, d_model=512, n_head=8, drop_prob=0.3, 
        ffn_hidden=2048, n_layer=1, visualize_attention=False, train_tri_plane=False, pos_emb=True
    )
    gaussians = GaussianModel(sh_degree=3, args=args)
    gaussians.load_ply(GAUSSIAN_PLY_PATH)
    print(f"[GS] ✓ Loaded {gaussians.get_xyz.shape[0]} points")

init_gaussian_renderer()


# ═══════════════════════════════════════════════════════════════
# Core Rendering Functions
# ═══════════════════════════════════════════════════════════════

def prepare_camera_matrices(width=RENDER_WIDTH, height=RENDER_HEIGHT, fov_y=0.8):
    aspect = width / height
    fov_x = 2.0 * math.atan(math.tan(fov_y / 2.0) * aspect)
    eye = np.array([0.0, 0.0, 2.5], dtype=np.float32)
    center = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    f = (center - eye) / np.linalg.norm(center - eye)
    s = np.cross(f, up) / np.linalg.norm(np.cross(f, up))
    u = np.cross(s, f)
    view = np.eye(4, dtype=np.float32)
    view[0,:3], view[1,:3], view[2,:3] = s, u, -f
    view[0,3], view[1,3], view[2,3] = -np.dot(s, eye), -np.dot(u, eye), np.dot(f, eye)
    znear, zfar = 0.01, 100.0
    tanHalfFovY, tanHalfFovX = math.tan(fov_y / 2.0), math.tan(fov_x / 2.0)
    proj = np.zeros((4, 4), dtype=np.float32)
    proj[0,0], proj[1,1] = 1.0 / tanHalfFovX, 1.0 / tanHalfFovY
    proj[2,2], proj[2,3] = -(zfar + znear) / (zfar - znear), -2.0*zfar*znear / (zfar - znear)
    proj[3,2] = -1.0
    v_t, p_t, cp_t = torch.from_numpy(view).cuda(), torch.from_numpy(proj).cuda(), torch.from_numpy(eye).cuda()
    return {'fov_x': fov_x, 'fov_y': fov_y, 'view_matrix': v_t, 'proj_matrix': p_t, 'full_proj': v_t @ p_t, 'campos': cp_t, 'width': width, 'height': height}

def render_single_frame_gaussian(offsets, cam):
    if not GAUSSIANS_AVAILABLE or gaussians is None:
        return _generate_test_frame(offsets, cam['width'], cam['height'])
    
    tanfovx, tanfovy = math.tan(cam['fov_x'] * 0.5), math.tan(cam['fov_y'] * 0.5)
    bg_color = torch.zeros(3, cam['height'], cam['width'], device='cuda')
    raster_settings = GaussianRasterizationSettings(
        image_height=cam['height'], image_width=cam['width'], tanfovx=tanfovx, tanfovy=tanfovy, 
        bg=bg_color, scale_modifier=1.0, viewmatrix=cam['view_matrix'], projmatrix=cam['full_proj'], 
        sh_degree=gaussians.active_sh_degree, campos=cam['campos'], prefiltered=False, debug=False
    )
    rasterizer = GaussianRasterizer(raster_settings=raster_settings)
    means3D_final = gaussians.get_xyz + offsets["dx"].squeeze(0)
    scales_final = gaussians.scaling_activation(gaussians._scaling + offsets["ds"].squeeze(0))
    rotations_final = torch.nn.functional.normalize(gaussians._rotation + offsets["dr"].squeeze(0), dim=-1)
    rendered_image, _, _ = rasterizer(means3D=means3D_final, means2D=torch.zeros_like(means3D_final, device='cuda'), shs=gaussians.get_features, colors_precomp=None, opacities=gaussians.opacity_activation(gaussians._opacity), scales=scales_final, rotations=rotations_final, cov3D_precomp=None)
    img_np = (rendered_image.detach().cpu().clamp(0, 1).numpy() * 255).astype(np.uint8).transpose(1, 2, 0)
    return img_np

def _generate_test_frame(offsets, width, height):
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    for y in range(height): frame[y, :] = [int(10+15*y/height), int(12+15*y/height), int(18+15*y/height)]
    cv2.circle(frame, (width//2, height//2-10), 90, (180, 160, 140), -1, cv2.LINE_AA)
    cv2.putText(frame, "3DGS [Test Mode]", (10, height-15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 120), 1)
    return frame

def frame_to_base64_jpeg(frame_rgb, quality=JPEG_QUALITY):
    _, jpeg_bytes = cv2.imencode('.jpg', cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(jpeg_bytes).decode('ascii')


# ═══════════════════════════════════════════════════════════════
# WebSocket Endpoint
# ═══════════════════════════════════════════════════════════════

camera = prepare_camera_matrices()

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_text()
            msg = json.loads(data)
            if msg.get('type') != 'chat': continue
            text = msg.get('data', '')
            llm_response = f"已收到您的指令：{text}。正在进行实时高斯渲染驱动..."
            await websocket.send_json({"type": "text", "data": llm_response})
            communicate = edge_tts.Communicate(llm_response, "zh-CN-XiaoxiaoNeural")
            audio_data = b""
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    audio_data += chunk["data"]
                    await websocket.send_bytes(chunk["data"])
            
            audio_feats, p_tensor, t_tensor, num_frames = prepare_inference_features(llm_response, audio_data, device=DEVICE, render_fps=RENDER_FPS)
            
            gt_offsets = None
            if lipsync_model is not None:
                pts_canonical = gaussians.get_xyz.unsqueeze(0) if gaussians is not None else None
                with torch.no_grad():
                    # Pass the pre-aligned audio_feats instead of the raw audio_tensor
                    gt_offsets = lipsync_model(audio_feats, p_tensor, t_tensor, annot_type='gaussiantalker', pts_canonical=pts_canonical)
            
            t_start = time.perf_counter()
            for i in range(num_frames):
                t_f = time.perf_counter()
                f_offs = {k: gt_offsets[k][:, i, :, :] if gt_offsets else torch.zeros(1, (gaussians.get_xyz.shape[0] if gaussians else 1024), (4 if k=='dr' else 3), device=DEVICE) for k in ["dx", "ds", "dr"]}
                frame_rgb = render_single_frame_gaussian(f_offs, camera)
                await websocket.send_json({"type": "video_frame", "data": frame_to_base64_jpeg(frame_rgb), "ts": int(i/RENDER_FPS*1000), "idx": i})
                await asyncio.sleep(max(0, FRAME_INTERVAL - (time.perf_counter()-t_f)))
            print(f"[Render] {num_frames} frames in {time.perf_counter()-t_start:.2f}s")
    except Exception as e: print(f"[WS] Error: {e}")
    finally: await websocket.close()

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8765)
