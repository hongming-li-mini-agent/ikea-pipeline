#!/usr/bin/env python3
"""
CLIP Style Embedding Generator
从 IKEA 产品图片提取风格向量 embedding
"""

import json
import os
import sys
import torch
import requests
import numpy as np
from pathlib import Path
from PIL import Image
from typing import Dict, Any, List, Optional
from transformers import CLIPProcessor, CLIPModel
import clip


def download_image(url: str, timeout: int = 30) -> Optional[Image.Image]:
    """下载图片"""
    try:
        response = requests.get(url, timeout=timeout, stream=True)
        response.raise_for_status()
        img = Image.open(response.raw)
        
        # 转换为 RGB
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        return img
    except Exception as e:
        return None


def load_clip_model(device: str = None):
    """加载 CLIP 模型"""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print(f"加载 CLIP 模型 (device: {device})...")
    
    # 方式1: 用 transformers
    try:
        model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14")
        processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
        model.to(device)
        model.eval()
        return model, processor, device
    except Exception as e:
        print(f"transformers 加载失败: {e}")
    
    # 方式2: 用 OpenAI clip 包
    try:
        model, preprocess = clip.load("ViT-L/14", device=device)
        model.eval()
        return model, preprocess, device
    except Exception as e:
        print(f"clip 包加载失败: {e}")
        raise RuntimeError("无法加载 CLIP 模型")


def extract_embedding_clip(
    model,
    preprocess,
    image: Image.Image,
    device: str = "cuda"
) -> Optional[np.ndarray]:
    """提取图片的 CLIP embedding"""
    try:
        # 用 clip 包
        if hasattr(preprocess, '__call__'):
            image_input = preprocess(image).unsqueeze(0).to(device)
            
            with torch.no_grad():
                image_features = model.encode_image(image_input)
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            
            return image_features.cpu().numpy().flatten()
    except Exception as e:
        print(f"  CLIP 特征提取失败: {e}")
    
    return None


def extract_embedding_transformers(
    model,
    processor,
    image: Image.Image,
    device: str = "cuda"
) -> Optional[np.ndarray]:
    """用 transformers 提取 embedding"""
    try:
        inputs = processor(images=image, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        with torch.no_grad():
            image_features = model.get_image_features(**inputs)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        
        return image_features.cpu().numpy().flatten()
    except Exception as e:
        print(f"  transformers 特征提取失败: {e}")
    
    return None


def process_products(
    input_file: str,
    output_file: str = "ikea_products_final.json",
    model_type: str = "transformers"
) -> List[Dict[str, Any]]:
    """
    处理产品列表，提取风格 embedding
    
    Args:
        input_file: 输入 JSON (ikea_products_with_dims.json)
        output_file: 输出 JSON
        model_type: "transformers" 或 "clip"
    
    Returns:
        处理后的产品列表
    """
    # 加载模型
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    if model_type == "transformers":
        model, processor, device = load_clip_model(device)
        extract_func = lambda img: extract_embedding_transformers(model, processor, img, device)
    else:
        model, preprocess, device = load_clip_model(device)
        extract_func = lambda img: extract_embedding_clip(model, preprocess, img, device)
    
    # 加载输入
    with open(input_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    products = data.get("products", [])
    print(f"加载了 {len(products)} 个产品")
    
    results = []
    success_count = 0
    fail_count = 0
    
    for i, product in enumerate(products):
        name = product.get("name", "")
        image_url = product.get("image_url", "")
        
        print(f"[{i+1}/{len(products)}] 处理: {name[:30]}...")
        
        if not image_url:
            print(f"  - 无图片 URL")
            product["style_embedding"] = None
            fail_count += 1
            results.append(product)
            continue
        
        # 下载图片
        image = download_image(image_url)
        if image is None:
            print(f"  - 图片下载失败")
            product["style_embedding"] = None
            fail_count += 1
            results.append(product)
            continue
        
        # 提取 embedding
        embedding = extract_func(image)
        
        if embedding is not None:
            # 转为 Python list (JSON 序列化)
            product["style_embedding"] = embedding.tolist()
            print(f"  ✓ embedding 形状: {embedding.shape}")
            success_count += 1
        else:
            print(f"  - embedding 提取失败")
            product["style_embedding"] = None
            fail_count += 1
        
        # 释放内存
        del image
        if i % 10 == 0 and torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        results.append(product)
    
    # 保存结果
    output_data = {
        "products": results,
        "total": len(results),
        "success": success_count,
        "failed": fail_count,
        "embedding_dim": 768 if model_type == "transformers" else 512,
        "model": f"openai/clip-vit-large-patch14" if model_type == "transformers" else "ViT-L/14"
    }
    
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
    
    print(f"\n处理完成!")
    print(f"  成功: {success_count}")
    print(f"  失败: {fail_count}")
    print(f"  保存到: {output_file}")
    
    return results


def search_by_style(
    products: List[Dict[str, Any]],
    query_image_url: str = None,
    query_text: str = None,
    top_k: int = 5
) -> List[Dict[str, Any]]:
    """
    按风格搜索相似产品
    
    Args:
        products: 产品列表
        query_image_url: 查询图片 URL
        query_text: 查询文本 (如 "modern sofa")
        top_k: 返回前 k 个结果
    
    Returns:
        按相似度排序的产品列表
    """
    # 加载模型
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess, _ = load_clip_model(device)
    
    # 获取查询向量
    if query_text:
        text_tokens = clip.tokenize([query_text]).to(device)
        with torch.no_grad():
            query_features = model.encode_text(text_tokens)
            query_features = query_features / query_features.norm(dim=-1, keepdim=True)
        query_vec = query_features.cpu().numpy().flatten()
    elif query_image_url:
        image = download_image(query_image_url)
        if image:
            query_vec = extract_embedding_clip(model, preprocess, image, device)
        else:
            return []
    else:
        return []
    
    # 计算相似度
    results = []
    for product in products:
        embedding = product.get("style_embedding")
        if embedding is None:
            continue
        
        embedding = np.array(embedding)
        similarity = np.dot(query_vec, embedding)
        
        results.append({
            **product,
            "similarity": float(similarity)
        })
    
    # 排序
    results.sort(key=lambda x: x.get("similarity", 0), reverse=True)
    
    return results[:top_k]


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="CLIP Style Embedding")
    parser.add_argument("--input", "-i", default="ikea_products_with_dims.json", help="输入文件")
    parser.add_argument("--output", "-o", default="ikea_products_final.json", help="输出文件")
    parser.add_argument("--model", "-m", default="transformers", 
                       choices=["transformers", "clip"], help="模型类型")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.input):
        print(f"输入文件不存在: {args.input}")
        print("请先运行 glb_parser.py")
        sys.exit(1)
    
    process_products(args.input, args.output, args.model)
