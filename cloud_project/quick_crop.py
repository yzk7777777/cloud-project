import os
import subprocess
import argparse

def crop_and_resize_video(input_path, output_path, target_size=512):
    """
    专门针对 1280x720 罗翔老师视频的裁剪缩放脚本。
    逻辑：从中心裁剪出 720x720(1:1)，然后缩放到 512x512。
    """
    if not os.path.exists(input_path):
        print(f"[Error] 输入文件不存在: {input_path}")
        return

    print(f"[INFO] 正在处理视频: {input_path}")
    
    # FFmpeg 命令解释：
    # crop=720:720:280:0 -> 裁剪 720x720 区域，x 轴平移 (1280-720)/2 = 280
    # scale=512:512 -> 缩放到模型标准分辨率
    filter_complex = f"crop=720:720:280:0,scale={target_size}:{target_size}"
    
    cmd = [
        "ffmpeg", "-y",
        "-i", input_path,
        "-vf", filter_complex,
        "-c:v", "libx264",
        "-crf", "18",     # 高质量压缩
        "-c:a", "copy",    # 音频流直接拷贝，由于是重建，音频质量必须保真
        output_path
    ]

    try:
        subprocess.run(cmd, check=True)
        print(f"[Success] 视频处理完成！已保存至: {output_path}")
        print(f"[Tip] 现在你可以使用这个 {target_size}x{target_size} 的视频重新运行 preprocess_avatar.py 了。")
    except subprocess.CalledProcessError as e:
        print(f"[Error] FFmpeg 运行失败，请确认系统已安装 FFmpeg。错误细节: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="数字人视频预裁剪脚本")
    parser.add_argument("--input", type=str, required=True, help="原始视频路径 (1280x720)")
    parser.add_argument("--output", type=str, default="prepared_video.mp4", help="输出视频路径")
    
    args = parser.parse_args()
    crop_and_resize_video(args.input, args.output)
