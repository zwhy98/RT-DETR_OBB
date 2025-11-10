"""RT-DETR OBB 预测结果与 GT 对比可视化"""

import argparse
import random
from pathlib import Path
import cv2
import numpy as np
from ultralytics import RTDETR


def xywhr_to_corners(cx, cy, w, h, angle):
    """xywhr 转角点"""
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    corners = np.array([[w/2, h/2], [w/2, -h/2], [-w/2, -h/2], [-w/2, h/2]])
    rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
    return (corners @ rot.T + np.array([cx, cy])).astype(np.int32)


def parse_obb_label(label_path, img_w, img_h):
    """解析 OBB 标签文件"""
    if not Path(label_path).exists():
        return []
    boxes = []
    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 9:
                continue
            cls = int(parts[0])
            coords = [float(x) for x in parts[1:9]]
            corners = np.array([
                [coords[0] * img_w, coords[1] * img_h],
                [coords[2] * img_w, coords[3] * img_h],
                [coords[4] * img_w, coords[5] * img_h],
                [coords[6] * img_w, coords[7] * img_h]
            ]).astype(np.int32)
            boxes.append((cls, corners))
    return boxes


def draw_obb(img, corners, label, color, thickness=2):
    """绘制旋转框"""
    for i in range(4):
        cv2.line(img, tuple(corners[i]), tuple(corners[(i+1)%4]), color, thickness)
    if label:
        x, y = corners[0]
        cv2.putText(img, label, (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', required=True, help='best.pt 路径')
    parser.add_argument('--images', required=True, help='图像目录')
    parser.add_argument('--labels', required=True, help='标签目录')
    parser.add_argument('--output', default='vis_results', help='输出目录')
    parser.add_argument('--conf', type=float, default=0.25, help='置信度阈值')
    parser.add_argument('--num', type=int, default=None, help='可视化数量(默认全部)')
    args = parser.parse_args()
    
    # 清理路径中的隐藏字符
    args.weights = args.weights.encode('ascii', 'ignore').decode('ascii').strip()
    args.images = args.images.encode('ascii', 'ignore').decode('ascii').strip()
    args.labels = args.labels.encode('ascii', 'ignore').decode('ascii').strip()
    
    # 加载模型
    print(f"加载模型: {args.weights}")
    model = RTDETR(args.weights)
    
    # 获取图像
    img_path = Path(args.images)
    imgs = list(img_path.glob("*.jpg")) + list(img_path.glob("*.png"))
    if args.num and len(imgs) > args.num:
        imgs = random.sample(imgs, args.num)
    
    # 创建输出目录
    out_path = Path(args.output)
    out_path.mkdir(parents=True, exist_ok=True)
    
    print(f"处理 {len(imgs)} 张图像...")
    
    for img_file in imgs:
        # 读取图像
        img = cv2.imread(str(img_file))
        h, w = img.shape[:2]
        img_combined = img.copy()
        
        # 1. 绘制 GT（绿色）
        label_file = Path(args.labels) / f"{img_file.stem}.txt"
        gt_boxes = parse_obb_label(label_file, w, h)
        for cls, corners in gt_boxes:
            draw_obb(img_combined, corners, f"GT:{cls}", (0, 255, 0), 2)
        
        # 2. 运行预测
        results = model.predict(str(img_file), conf=args.conf, verbose=False)[0]
        
        # 3. 绘制预测（红色）
        pred_count = 0
        if results.obb is not None and len(results.obb) > 0:
            xywhr = results.obb.xywhr.cpu().numpy()
            confs = results.obb.conf.cpu().numpy()
            cls_ids = results.obb.cls.cpu().numpy().astype(int)
            
            for i in range(len(xywhr)):
                cx, cy, box_w, box_h, angle = xywhr[i]
                corners = xywhr_to_corners(cx, cy, box_w, box_h, angle)
                label = f"P:{cls_ids[i]} {confs[i]:.2f}"
                draw_obb(img_combined, corners, label, (0, 0, 255), 2)
                pred_count += 1
        
        # 保存结果
        out_file = out_path / f"{img_file.stem}_vis.jpg"
        cv2.imwrite(str(out_file), img_combined)
        print(f"  {img_file.name}: GT={len(gt_boxes)}, Pred={pred_count}")
    
    print(f"\n完成！结果保存到: {out_path}")


if __name__ == "__main__":
    main()
