#!/usr/bin/env python3
"""
GLB Dimension Parser
下载 IKEA GLB 模型 → 解析尺寸 → 删除文件
"""

import json
import os
import sys
import tempfile
import trimesh
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional, List
import requests


def download_glb(url: str, dest_path: str, timeout: int = 60) -> bool:
    """下载 GLB 文件"""
    try:
        response = requests.get(url, timeout=timeout, stream=True)
        response.raise_for_status()
        
        with open(dest_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        
        return True
    except Exception as e:
        print(f"下载失败: {e}")
        return False


def parse_glb_dimensions(glb_path: str) -> Optional[Dict[str, float]]:
    """
    解析 GLB 文件的尺寸 (宽 X, 深 Y, 高 Z)
    单位: 米
    
    Returns:
        {"width": x, "depth": y, "height": z} 或 None
    """
    try:
        # 加载 GLB/GLTF
        mesh = trimesh.load(glb_path, force='mesh')
        
        # 获取包围盒
        bounds = mesh.bounds  # [[x_min, y_min, z_min], [x_max, y_max, z_max]]
        
        if bounds is None or len(bounds) != 2:
            return None
        
        # 计算尺寸 (转换为米 - 假设原始单位是毫米)
        # IKEA 的 GLB 单位通常是毫米
        dimensions = bounds[1] - bounds[0]
        
        # 检测单位: 如果尺寸超过 10 米，认为是毫米单位
        max_dim = max(dimensions)
        if max_dim > 10:
            # 毫米 → 米
            dimensions = dimensions / 1000.0
        
        return {
            "width": float(dimensions[0]),   # X 轴
            "depth": float(dimensions[1]),    # Y 轴
            "height": float(dimensions[2])     # Z 轴
        }
        
    except Exception as e:
        print(f"解析失败: {e}")
        return None


def get_mesh_center(glb_path: str) -> Optional[Dict[str, float]]:
    """获取模型中心点 (用于定位)"""
    try:
        mesh = trimesh.load(glb_path, force='mesh')
        center = mesh.centroid
        
        max_dim = max(abs(center))
        if max_dim > 10:
            center = center / 1000.0
        
        return {
            "x": float(center[0]),
            "y": float(center[1]),
            "z": float(center[2])
        }
    except:
        return None


def process_products(
    input_file: str,
    output_file: str = "ikea_products_with_dims.json",
    temp_dir: str = None
) -> List[Dict[str, Any]]:
    """
    处理 IKEA 产品列表:
    1. 下载 GLB
    2. 解析尺寸
    3. 删除 GLB
    4. 保存结果
    
    Args:
        input_file: 输入 JSON (ikea_products.json)
        output_file: 输出 JSON
        temp_dir: 临时目录
    
    Returns:
        处理后的产品列表
    """
    # 创建临时目录
    if temp_dir is None:
        temp_dir = tempfile.mkdtemp(prefix="ikea_glb_")
    
    os.makedirs(temp_dir, exist_ok=True)
    
    # 加载输入
    with open(input_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    products = data.get("products", [])
    print(f"加载了 {len(products)} 个产品")
    
    results = []
    success_count = 0
    fail_count = 0
    
    for i, product in enumerate(products):
        sku_id = product.get("sku_id", "")
        model_url = product.get("model_url")
        
        print(f"[{i+1}/{len(products)}] 处理: {product.get('name', '')[:30]}...")
        
        if not model_url:
            print(f"  - 无模型 URL，跳过")
            product["dimensions"] = None
            product["center"] = None
            fail_count += 1
            results.append(product)
            continue
        
        # 下载 GLB
        glb_path = os.path.join(temp_dir, f"{sku_id}.glb")
        
        if not download_glb(model_url, glb_path):
            print(f"  - 下载失败")
            product["dimensions"] = None
            product["center"] = None
            fail_count += 1
            results.append(product)
            continue
        
        # 解析尺寸
        dimensions = parse_glb_dimensions(glb_path)
        center = get_mesh_center(glb_path)
        
        if dimensions:
            print(f"  ✓ 尺寸: {dimensions['width']:.2f} x {dimensions['depth']:.2f} x {dimensions['height']:.2f} m")
            product["dimensions"] = dimensions
            product["center"] = center
            success_count += 1
        else:
            print(f"  - 解析失败")
            product["dimensions"] = None
            product["center"] = None
            fail_count += 1
        
        # 删除 GLB 文件
        try:
            os.remove(glb_path)
            print(f"  - 已删除 GLB")
        except:
            pass
        
        results.append(product)
    
    # 清理临时目录
    try:
        os.rmdir(temp_dir)
    except:
        pass
    
    # 保存结果
    output_data = {
        "products": results,
        "total": len(results),
        "success": success_count,
        "failed": fail_count,
        "unit": "meter"
    }
    
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
    
    print(f"\n处理完成!")
    print(f"  成功: {success_count}")
    print(f"  失败: {fail_count}")
    print(f"  保存到: {output_file}")
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="GLB Dimension Parser")
    parser.add_argument("--input", "-i", default="ikea_products.json", help="输入文件")
    parser.add_argument("--output", "-o", default="ikea_products_with_dims.json", help="输出文件")
    parser.add_argument("--temp-dir", "-t", default=None, help="临时目录")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.input):
        print(f"输入文件不存在: {args.input}")
        print("请先运行 ikea_scraper.py")
        sys.exit(1)
    
    process_products(args.input, args.output, args.temp_dir)
