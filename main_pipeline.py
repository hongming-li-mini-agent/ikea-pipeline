#!/usr/bin/env python3
"""
Main Pipeline - IKEA 3DGS Virtual Staging
串联所有处理流程
"""

import os
import sys
import json
import argparse
from pathlib import Path


def step1_scraper(output: str = "ikea_products.json", limit: int = 100):
    """Step 1: 抓取 IKEA 产品"""
    print("\n" + "="*50)
    print("Step 1: 抓取 IKEA 产品")
    print("="*50)
    
    from ikea_scraper import scrape_ikea_products
    
    products = scrape_ikea_products(output, limit)
    return products


def step2_glb_parser(input_file: str, output_file: str = "ikea_products_with_dims.json"):
    """Step 2: 解析 GLB 尺寸"""
    print("\n" + "="*50)
    print("Step 2: 解析 GLB 尺寸")
    print("="*50)
    
    from glb_parser import process_products
    
    results = process_products(input_file, output_file)
    return results


def step3_clip_embedding(
    input_file: str, 
    output_file: str = "ikea_products_final.json",
    model_type: str = "transformers"
):
    """Step 3: CLIP 风格提取"""
    print("\n" + "="*50)
    print("Step 3: CLIP 风格提取")
    print("="*50)
    
    from clip_embedding import process_products
    
    results = process_products(input_file, output_file, model_type)
    return results


def step4_floor_detection(
    input_file: str,
    output_file: str = None,
    threshold: float = 0.02
):
    """Step 4: 3DGS 地面检测"""
    print("\n" + "="*50)
    print("Step 4: 3DGS 地面检测")
    print("="*50)
    
    from gs_floor_detector import detect_and_level
    
    result = detect_and_level(input_file, output_file, threshold)
    return result


def step5_atiss_layout(
    room_width: float,
    room_depth: float,
    ikea_file: str = None,
    output: str = "layout.json"
):
    """Step 5: ATISS 布局生成"""
    print("\n" + "="*50)
    print("Step 5: ATISS 布局生成")
    print("="*50)
    
    from atiss_layout import ATISSWrapper, generate_with_ikea_matching, save_layout
    
    # 生成布局
    atiss = ATISSWrapper()
    layouts = atiss.generate_layout(
        room_width=room_width,
        room_depth=room_depth,
        num_objects=8
    )
    
    # 匹配 IKEA (如果提供)
    if ikea_file and os.path.exists(ikea_file):
        with open(ikea_file, "r") as f:
            ikea_data = json.load(f)
        
        layouts = generate_with_ikea_matching(layouts, ikea_data.get("products", []))
    
    # 保存
    room_dims = {
        "width": room_width,
        "depth": room_depth,
        "unit": "meter"
    }
    save_layout(layouts, room_dims, output)
    
    return layouts


def run_full_pipeline(
    ikea_limit: int = 100,
    ikea_output: str = "ikea_products.json",
    glb_output: str = "ikea_products_with_dims.json",
    final_output: str = "ikea_products_final.json",
    room_file: str = None,
    room_output: str = None,
    layout_output: str = "layout.json",
    room_width: float = 5.0,
    room_depth: float = 4.0
):
    """
    运行完整 pipeline
    
    Args:
        ikea_limit: IKEA 产品数量
        ikea_output: IKEA 产品输出
        glb_output: 含尺寸的产品输出
        final_output: 最终输出 (含 embedding)
        room_file: 3DGS 房间文件
        room_output: 处理后的房间文件
        layout_output: 布局输出
        room_width: 房间宽度 (米)
        room_depth: 房间深度 (米)
    """
    print("\n" + "#"*60)
    print("# IKEA 3DGS Virtual Staging Pipeline")
    print("#"*60)
    
    # Step 1: 抓取 IKEA
    print("\n>>> 开始 Step 1...")
    if not os.path.exists(ikea_output):
        step1_scraper(ikea_output, ikea_limit)
    else:
        print(f"跳过 (已存在: {ikea_output})")
    
    # Step 2: 解析 GLB
    print("\n>>> 开始 Step 2...")
    if not os.path.exists(glb_output):
        step2_glb_parser(ikea_output, glb_output)
    else:
        print(f"跳过 (已存在: {glb_output})")
    
    # Step 3: CLIP embedding
    print("\n>>> 开始 Step 3...")
    if not os.path.exists(final_output):
        step3_clip_embedding(glb_output, final_output)
    else:
        print(f"跳过 (已存在: {final_output})")
    
    # Step 4: 房间处理 (可选)
    if room_file:
        print("\n>>> 开始 Step 4...")
        step4_floor_detection(room_file, room_output)
    
    # Step 5: 布局生成
    print("\n>>> 开始 Step 5...")
    step5_atiss_layout(
        room_width=room_width,
        room_depth=room_depth,
        ikea_file=final_output,
        output=layout_output
    )
    
    print("\n" + "#"*60)
    print("# Pipeline 完成!")
    print("#"*60)
    print(f"\n输出文件:")
    print(f"  - IKEA 产品库: {final_output}")
    print(f"  - 家具布局: {layout_output}")


def main():
    parser = argparse.ArgumentParser(description="IKEA 3DGS Pipeline")
    
    # 通用参数
    parser.add_argument("--skip-ikea", action="store_true", help="跳过 IKEA 抓取")
    parser.add_argument("--skip-glb", action="store_true", help="跳过 GLB 解析")
    parser.add_argument("--skip-clip", action="store_true", help="跳过 CLIP")
    parser.add_argument("--limit", type=int, default=100, help="产品数量")
    
    # 文件参数
    parser.add_argument("--ikea-output", default="ikea_products.json")
    parser.add_argument("--glb-output", default="ikea_products_with_dims.json")
    parser.add_argument("--final-output", default="ikea_products_final.json")
    
    # 房间参数
    parser.add_argument("--room-file", help="3DGS 房间文件")
    parser.add_argument("--room-output", help="处理后的房间文件")
    
    # 布局参数
    parser.add_argument("--layout-output", default="layout.json")
    parser.add_argument("--room-width", type=float, default=5.0)
    parser.add_argument("--room-depth", type=float, default=4.0)
    
    # 单步执行
    parser.add_argument("--step", choices=["1", "2", "3", "4", "5", "all"], 
                       default="all", help="执行哪一步")
    
    args = parser.parse_args()
    
    if args.step == "all":
        # 运行完整 pipeline
        run_full_pipeline(
            ikea_limit=args.limit,
            ikea_output=args.ikea_output,
            glb_output=args.glb_output,
            final_output=args.final_output,
            room_file=args.room_file,
            room_output=args.room_output,
            layout_output=args.layout_output,
            room_width=args.room_width,
            room_depth=args.room_depth
        )
    
    elif args.step == "1":
        step1_scraper(args.ikea_output, args.limit)
    
    elif args.step == "2":
        step2_glb_parser(args.ikea_output, args.glb_output)
    
    elif args.step == "3":
        step3_clip_embedding(args.glb_output, args.final_output)
    
    elif args.step == "4":
        if not args.room_file:
            print("错误: 需要 --room-file 参数")
            sys.exit(1)
        step4_floor_detection(args.room_file, args.room_output)
    
    elif args.step == "5":
        step5_atiss_layout(
            args.room_width,
            args.room_depth,
            args.final_output,
            args.layout_output
        )


if __name__ == "__main__":
    main()
