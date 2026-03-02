#!/usr/bin/env python3
"""
3DGS Floor Detection & Leveling
使用 Open3D + RANSAC 检测地面并进行水平校准
支持格式: .ply, .lcc
"""

import json
import os
import sys
import numpy as np
import open3d as o3d
from pathlib import Path
from typing import Dict, Any, Tuple, Optional, List


def load_point_cloud(file_path: str) -> Optional[o3d.geometry.PointCloud]:
    """
    加载点云文件
    
    支持格式:
    - .ply: 使用 Open3D 直接加载
    - .lcc: LCC 格式 (需要转换)
    - .xyz: XYZ 格式
    
    Args:
        file_path: 文件路径
    
    Returns:
        Open3D PointCloud 或 None
    """
    path = Path(file_path)
    suffix = path.suffix.lower()
    
    try:
        if suffix == ".ply":
            # PLY 格式 - Open3D 直接支持
            pcd = o3d.io.read_point_cloud(file_path)
            if pcd.is_empty():
                print(f"  警告: PLY 文件为空")
                return None
            print(f"  加载 PLY: {len(pcd.points)} 点")
            return pcd
        
        elif suffix == ".lcc":
            # LCC 格式 - 需要解析
            return load_lcc(file_path)
        
        elif suffix == ".xyz":
            pcd = o3d.io.read_point_cloud(file_path)
            return pcd
        
        else:
            print(f"  不支持的格式: {suffix}")
            return None
    
    except Exception as e:
        print(f"  加载失败: {e}")
        return None


def load_lcc(lcc_path: str) -> Optional[o3d.geometry.PointCloud]:
    """
    加载 LCC 格式点云
    
    LCC 格式通常是文本或二进制格式
    这里尝试解析常见的 LCC 变体
    """
    try:
        # 尝试作为 XYZ 文本加载
        pcd = o3d.io.read_point_cloud(lcc_path)
        if not pcd.is_empty():
            return pcd
        
        # 尝试解析自定义格式
        points = []
        colors = []
        
        with open(lcc_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 3:
                    try:
                        x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
                        points.append([x, y, z])
                        
                        if len(parts) >= 6:
                            r, g, b = float(parts[3])/255, float(parts[4])/255, float(parts[5])/255
                            colors.append([r, g, b])
                    except:
                        continue
        
        if not points:
            return None
        
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(np.array(points))
        
        if colors:
            pcd.colors = o3d.utility.Vector3dVector(np.array(colors))
        
        print(f"  解析 LCC: {len(pcd.points)} 点")
        return pcd
        
    except Exception as e:
        print(f"  LCC 解析失败: {e}")
        return None


def detect_floor_ransac(
    pcd: o3d.geometry.PointCloud,
    distance_threshold: float = 0.02,
    ransac_n: int = 3,
    num_iterations: int = 1000
) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """
    使用 RANSAC 检测地面平面
    
    Args:
        pcd: 点云
        distance_threshold: 距离阈值 (米)
        ransac_n: 每次采样的点数
        num_iterations: 迭代次数
    
    Returns:
        (平面参数 [a,b,c,d], 内点索引) 或 (None, [])
        平面方程: ax + by + cz + d = 0
    """
    print(f"  RANSAC 平面检测...")
    
    # 下采样以加速
    pcd_down = pcd.voxel_down_sample(voxel_size=0.05)
    
    if len(pcd_down.points) < 100:
        print(f"  点太少，跳过下采样")
        pcd_down = pcd
    
    # RANSAC 平面分割
    plane_model, inliers = pcd_down.segment_plane(
        distance_threshold=distance_threshold,
        ransac_n=ransac_n,
        num_iterations=num_iterations
    )
    
    a, b, c, d = plane_model
    print(f"  平面方程: {a:.3f}x + {b:.3f}y + {c:.3f}z + {d:.3f} = 0")
    print(f"  内点数量: {len(inliers)}/{len(pcd_down.points)}")
    
    # 法向量
    normal = np.array([a, b, c])
    normal_norm = np.linalg.norm(normal)
    
    if normal_norm > 0:
        normal = normal / normal_norm
    
    print(f"  法向量: [{normal[0]:.3f}, {normal[1]:.3f}, {normal[2]:.3f}]")
    
    return plane_model, inliers


def calculate_rotation_to_horizontal(plane_model: np.ndarray) -> np.ndarray:
    """
    计算旋转矩阵，使地面水平 (法向量朝上)
    
    目标法向量: (0, 1, 0) - Y 轴朝上
    
    Args:
        plane_model: 平面方程参数 [a,b,c,d]
    
    Returns:
        3x3 旋转矩阵
    """
    a, b, c, _ = plane_model
    
    # 当前法向量
    normal = np.array([a, b, c])
    normal = normal / np.linalg.norm(normal)
    
    # 目标法向量 (Y 轴朝上)
    target = np.array([0, 1, 0])
    
    # 计算旋转轴和角度
    rotation_axis = np.cross(normal, target)
    rotation_axis_norm = np.linalg.norm(rotation_axis)
    
    if rotation_axis_norm < 1e-6:
        # 法向量已经朝上，不需要旋转
        return np.eye(3)
    
    rotation_axis = rotation_axis / rotation_axis_norm
    
    # 夹角
    angle = np.arccos(np.dot(normal, target))
    
    # 罗德里格斯公式
    K = np.array([
        [0, -rotation_axis[2], rotation_axis[1]],
        [rotation_axis[2], 0, -rotation_axis[0]],
        [-rotation_axis[1], rotation_axis[0], 0]
    ])
    
    R = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * np.dot(K, K)
    
    return R


def level_point_cloud(
    pcd: o3d.geometry.PointCloud,
    plane_model: np.ndarray
) -> o3d.geometry.PointCloud:
    """
    水平校正点云
    
    Args:
        pcd: 原始点云
        plane_model: 地面平面参数
    
    Returns:
        校正后的点云
    """
    print(f"  水平校正...")
    
    # 计算旋转矩阵
    R = calculate_rotation_to_horizontal(plane_model)
    
    # 应用旋转
    points = np.asarray(pcd.points)
    points_rotated = np.dot(points, R.T)
    
    # 调整 Y 坐标，使地面在 Y=0
    # 找到地面的 Y 范围
    y_min = points_rotated[:, 1].min()
    print(f"  地面 Y 范围: [{y_min:.3f}, {points_rotated[:, 1].max():.3f}]")
    
    # 将地面移到 Y=0
    points_rotated[:, 1] = points_rotated[:, 1] - y_min
    
    # 创建新的点云
    pcd_leveled = o3d.geometry.PointCloud()
    pcd_leveled.points = o3d.utility.Vector3dVector(points_rotated)
    
    # 保留颜色
    if pcd.has_colors():
        pcd_leveled.colors = pcd.colors
    
    return pcd_leveled


def detect_and_level(
    file_path: str,
    output_path: str = None,
    distance_threshold: float = 0.02
) -> Dict[str, Any]:
    """
    主函数: 检测地面并水平校正
    
    Args:
        file_path: 输入点云文件
        output_path: 输出文件 (.ply)
        distance_threshold: RANSAC 距离阈值
    
    Returns:
        处理结果字典
    """
    print(f"\n处理文件: {file_path}")
    
    # 加载点云
    pcd = load_point_cloud(file_path)
    if pcd is None:
        return {"success": False, "error": "加载失败"}
    
    # 检测地面
    plane_model, inliers = detect_floor_ransac(
        pcd, 
        distance_threshold=distance_threshold
    )
    
    if plane_model is None or len(inliers) < 100:
        return {"success": False, "error": "地面检测失败"}
    
    # 水平校正
    pcd_leveled = level_point_cloud(pcd, plane_model)
    
    # 保存结果
    if output_path:
        o3d.io.write_point_cloud(output_path, pcd_leveled)
        print(f"  已保存: {output_path}")
    
    # 统计信息
    points = np.asarray(pcd_leveled.points)
    
    result = {
        "success": True,
        "input_file": file_path,
        "output_file": output_path,
        "point_count": len(pcd_leveled.points),
        "plane_model": {
            "a": float(plane_model[0]),
            "b": float(plane_model[1]),
            "c": float(plane_model[2]),
            "d": float(plane_model[3])
        },
        "inlier_count": len(inliers),
        "bounding_box": {
            "x_min": float(points[:, 0].min()),
            "x_max": float(points[:, 0].max()),
            "y_min": float(points[:, 1].min()),
            "y_max": float(points[:, 1].max()),
            "z_min": float(points[:, 2].min()),
            "z_max": float(points[:, 2].max())
        },
        "room_dimensions": {
            "width": float(points[:, 0].max() - points[:, 0].min()),
            "depth": float(points[:, 2].max() - points[:, 2].min()),
            "height": float(points[:, 1].max() - points[:, 1].min())
        },
        "unit": "meter"
    }
    
    print(f"\n处理完成!")
    print(f"  点数: {result['point_count']}")
    print(f"  房间尺寸: {result['room_dimensions']['width']:.2f} x {result['room_dimensions']['depth']:.2f} x {result['room_dimensions']['height']:.2f} m")
    
    return result


def batch_process(
    input_dir: str,
    output_dir: str = None,
    extensions: List[str] = [".ply", ".lcc"],
    distance_threshold: float = 0.02
) -> List[Dict[str, Any]]:
    """
    批量处理目录中的点云文件
    
    Args:
        input_dir: 输入目录
        output_dir: 输出目录
        extensions: 处理的扩展名
    
    Returns:
        处理结果列表
    """
    input_path = Path(input_dir)
    
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    
    # 查找文件
    files = []
    for ext in extensions:
        files.extend(input_path.glob(f"*{ext}"))
    
    print(f"找到 {len(files)} 个文件")
    
    results = []
    for file_path in files:
        output_path = None
        if output_dir:
            output_path = str(Path(output_dir) / (file_path.stem + "_leveled.ply"))
        
        result = detect_and_level(
            str(file_path),
            output_path,
            distance_threshold
        )
        results.append(result)
    
    # 保存汇总
    summary = {
        "total": len(results),
        "success": sum(1 for r in results if r.get("success")),
        "failed": sum(1 for r in results if not r.get("success")),
        "results": results
    }
    
    summary_file = os.path.join(output_dir or input_dir, "processing_summary.json")
    with open(summary_file, "w") as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n批量处理完成!")
    print(f"  成功: {summary['success']}")
    print(f"  失败: {summary['failed']}")
    print(f"  汇总: {summary_file}")
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="3DGS Floor Detection & Leveling")
    parser.add_argument("input", help="输入文件或目录")
    parser.add_argument("-o", "--output", default=None, help="输出文件或目录")
    parser.add_argument("-t", "--threshold", type=float, default=0.02, 
                       help="RANSAC 距离阈值 (米)")
    parser.add_argument("--batch", action="store_true", help="批量处理目录")
    
    args = parser.parse_args()
    
    if args.batch:
        batch_process(args.input, args.output, distance_threshold=args.threshold)
    else:
        detect_and_level(args.input, args.output, args.threshold)
