import os
import sys
import argparse

# 在云端项目根目录下，直接引用 data_utils
# When in cloud project root, reference data_utils directly
from data_utils.process import (
    extract_audio, 
    extract_images, 
    extract_semantics, 
    extract_background, 
    extract_torso_and_gt, 
    extract_landmarks,
    face_tracking, 
    save_transforms
)

def run_avatar_reconstruction(video_path, task_id=-1):
    """
    封装模块 1：高斯头像重建预处理
    负责从视频中提取 3DGS 建模所需的基础几何与内外参数据。
    """
    base_dir = os.path.dirname(video_path)
    wav_path = os.path.join(base_dir, 'aud.wav')
    ori_imgs_dir = os.path.join(base_dir, 'ori_imgs')
    parsing_dir = os.path.join(base_dir, 'parsing')
    gt_imgs_dir = os.path.join(base_dir, 'gt_imgs')
    torso_imgs_dir = os.path.join(base_dir, 'torso_imgs')

    os.makedirs(ori_imgs_dir, exist_ok=True)
    os.makedirs(parsing_dir, exist_ok=True)
    os.makedirs(gt_imgs_dir, exist_ok=True)
    os.makedirs(torso_imgs_dir, exist_ok=True)

    print(f"--- [Avatar Reconstruction] Starting for {video_path} ---")

    # 1. 提取音频 (为 3DMM 追踪做参考)
    if task_id in [-1, 1]:
        extract_audio(video_path, wav_path)

    # 2. 抽帧 (25 FPS)
    if task_id in [-1, 3]:
        extract_images(video_path, ori_imgs_dir, fps=25)

    # 3. 语义分割 (Face Parsing)
    if task_id in [-1, 4]:
        extract_semantics(ori_imgs_dir, parsing_dir)

    # 4. 提取背景
    if task_id in [-1, 5]:
        extract_background(base_dir, ori_imgs_dir)

    # 5. 生成 Torso 和 GT 图像
    if task_id in [-1, 6]:
        extract_torso_and_gt(base_dir, ori_imgs_dir)

    # 6. 提取 2D Landmarks (Task 7) - 追踪的先决条件
    if task_id in [-1, 7]:
        extract_landmarks(ori_imgs_dir)

    # 7. 核心：3DMM 面部追踪 (Task 8)
    if task_id in [-1, 8]:
        face_tracking(ori_imgs_dir)

    # 8. 保存内外参 json
    if task_id in [-1, 9]:
        save_transforms(base_dir, ori_imgs_dir)

    print(f"--- [Avatar Reconstruction] Completed! ---")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--path', type=str, required=True, help="Path to video file")
    parser.add_argument('--task', type=int, default=-1, help="Specific task ID if not running all")
    args = parser.parse_args()
    
    run_avatar_reconstruction(args.path, args.task)
