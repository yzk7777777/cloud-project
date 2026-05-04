import os
import sys
import argparse

# 在云端项目根目录下，直接引用相关逻辑
# When in cloud project root, reference project files directly
from data_utils.process import extract_audio_features, extract_landmarks

def run_training_preparation(video_data_dir, asr_mode='wav2vec'):
    """
    封装模块 2：训练特征准备
    负责生成驱动模型所需的音频特征 (Wav2Vec2) 和中文专属特征 (音素、声调)。
    """
    print(f"--- [Training Preparation] Starting for {video_data_dir} ---")
    
    wav_path = os.path.join(video_data_dir, 'aud.wav')
    ori_imgs_dir = os.path.join(video_data_dir, 'ori_imgs')

    # 1. 提取 Wav2Vec2/DeepSpeech 特征
    if os.path.exists(wav_path):
        extract_audio_features(wav_path, mode=asr_mode)
    else:
        print(f"[Error] aud.wav not found in {video_data_dir}")

    # 2. 提取中文“Plan B”增强特征 (Phonemes & Tones)
    # 这部分会调用我们之前在云端目录下写的 data_utils/process_mfa.py 逻辑
    mfa_script = os.path.join(os.path.dirname(__file__), 'data_utils', 'process_mfa.py')
    if os.path.exists(mfa_script):
        cmd = f"python {mfa_script} {video_data_dir}"
        print(f"[INFO] Executing: {cmd}")
        os.system(cmd)
    else:
        print("[Warning] data_utils/process_mfa.py not found, skipping Chinese feature extraction.")

    print(f"--- [Training Preparation] Completed! ---")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('path', type=str, help="Path to data directory (e.g., data/vedio_data1)")
    parser.add_argument('--asr', type=str, default='wav2vec', help="wav2vec or deepspeech")
    args = parser.parse_args()
    
    run_training_preparation(args.path, args.asr)
