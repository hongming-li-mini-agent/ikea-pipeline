#!/usr/bin/env python3
"""
IKEA Product Scraper
抓取 IKEA 大件家具 SKU (~100个)
"""

import json
import requests
import time
import os
from typing import List, Dict, Any, Optional

CLIENT_ID = "4863e7d2-1428-4324-890b-ae5dede24fc6"
DEFAULT_COUNTRY = "us"
DEFAULT_LANGUAGE = "en"

# IKEA 大件家具搜索关键词 (目标 ~100 SKU)
SEARCH_QUERIES = [
    # 客厅
    "2 seater sofa", "3 seater sofa", "sofa bed",
    "armchair", "coffee table", "TV bench", "side table", "console table",
    "floor lamp", "pendant lamp", "TV cabinet",
    # 卧室
    "bed frame queen", "bed frame double", "nightstand", 
    "wardrobe", "chest of drawers", "dresser",
    # 餐厅
    "dining table 4", "dining table 6", "dining chair", 
    "sideboard", "bar table", "bar stool",
    # 储物
    "bookshelf", "storage cabinet", "open shelving",
    "bedside table", "mirror", "dressing table",
    # 其他
    "desk", "office chair", "garden chair", "bench",
    "rug", "curtain", "plant pot", "wall shelf"
]

# 分类映射
CATEGORY_MAP = {
    "sofa": "living_room",
    "armchair": "living_room",
    "coffee table": "living_room",
    "TV bench": "living_room",
    "TV cabinet": "living_room",
    "side table": "living_room",
    "console table": "living_room",
    "floor lamp": "living_room",
    "pendant lamp": "living_room",
    "bed frame": "bedroom",
    "nightstand": "bedroom",
    "bedside table": "bedroom",
    "wardrobe": "bedroom",
    "chest of drawers": "bedroom",
    "dresser": "bedroom",
    "dining table": "dining",
    "dining chair": "dining",
    "sideboard": "dining",
    "bar table": "dining",
    "bar stool": "dining",
    "bookshelf": "storage",
    "storage cabinet": "storage",
    "open shelving": "storage",
    "desk": "office",
    "office chair": "office",
    "bench": "general",
    "rug": "decor",
    "curtain": "decor",
    "plant pot": "decor",
    "mirror": "decor",
    "wall shelf": "decor",
    "dressing table": "bedroom",
    "sofa bed": "living_room",
    "garden chair": "outdoor"
}


def categorize_product(name: str) -> str:
    """根据产品名称确定分类"""
    name_lower = name.lower()
    for keyword, category in CATEGORY_MAP.items():
        if keyword in name_lower:
            return category
    return "general"


def search_ikea_products(
    query: str,
    country: str = DEFAULT_COUNTRY,
    language: str = DEFAULT_LANGUAGE,
    size: int = 20
) -> List[Dict[str, Any]]:
    """搜索 IKEA 产品"""
    url = f"https://sik.search.blue.cdtapps.com/{country}/{language}/search-result-page"
    params = {
        "q": query,
        "types": "PRODUCT",
        "size": size
    }
    headers = {"X-Client-Id": CLIENT_ID}
    
    try:
        response = requests.get(url, params=params, headers=headers, timeout=30)
        response.raise_for_status()
        data = response.json()
        
        products = []
        search_result = data.get("searchResultPage", {})
        items = search_result.get("products", {}).get("main", {}).get("items", [])
        
        for item in items:
            if not item:
                continue
            
            product_no = item.get("productNo") or item.get("itemNo")
            if not product_no:
                continue
                
            name = item.get("name", "")
            if isinstance(name, str) and "|" in name:
                name = name.split("|")[0].strip()
            
            # 价格
            price_data = item.get("price", {})
            price = {
                "num": price_data.get("num", 0),
                "currency": price_data.get("currencyCode", "USD")
            }
            
            # 图片
            image_url = item.get("mainImageUrl") or item.get("imageUrl") or ""
            
            # 产品链接
            pip_url = item.get("pipUrl") or item.get("url") or ""
            
            products.append({
                "sku_id": str(product_no),
                "name": name,
                "category": categorize_product(name),
                "price": price,
                "image_url": image_url,
                "product_url": f"https://www.ikea.com/{country}/{language}/products/{product_no}",
                "search_query": query
            })
        
        return products
        
    except Exception as e:
        print(f"搜索 '{query}' 失败: {e}")
        return []


def check_model_exists(
    item_no: str,
    country: str = DEFAULT_COUNTRY,
    language: str = DEFAULT_LANGUAGE
) -> bool:
    """检查产品是否有 3D 模型"""
    url = f"https://web-api.ikea.com/{country}/{language}/rotera/data/exists/{item_no}/"
    headers = {"X-Client-Id": CLIENT_ID}
    
    try:
        response = requests.get(url, headers=headers, timeout=10)
        if response.ok:
            data = response.json()
            return data.get("hasModel", False) or data.get("exists", False)
    except:
        pass
    return False


def get_model_url(
    item_no: str,
    country: str = DEFAULT_COUNTRY,
    language: str = DEFAULT_LANGUAGE
) -> Optional[str]:
    """获取 3D 模型 URL"""
    url = f"https://web-api.ikea.com/{country}/{language}/rotera/data/model/{item_no}/"
    headers = {"X-Client-Id": CLIENT_ID}
    
    try:
        response = requests.get(url, headers=headers, timeout=10)
        if response.ok:
            data = response.json()
            model_url = (
                data.get("model", {}).get("url") or
                data.get("modelUrl") or
                data.get("models", [{}])[0].get("url")
            )
            return model_url
    except Exception as e:
        print(f"获取模型 URL 失败 ({item_no}): {e}")
    return None


def scrape_ikea_products(
    output_file: str = "ikea_products.json",
    target_count: int = 100,
    delay: float = 1.5
) -> List[Dict[str, Any]]:
    """
    主函数: 抓取 IKEA 产品
    
    Args:
        output_file: 输出 JSON 文件名
        target_count: 目标产品数量
        delay: 请求间隔 (秒)
    
    Returns:
        产品列表
    """
    all_products = []
    seen_ids = set()
    
    print(f"开始抓取 IKEA 产品 (目标: {target_count})...")
    print(f"搜索关键词数量: {len(SEARCH_QUERIES)}")
    
    for i, query in enumerate(SEARCH_QUERIES):
        if len(all_products) >= target_count:
            break
            
        print(f"[{i+1}/{len(SEARCH_QUERIES)}] 搜索: {query}")
        
        products = search_ikea_products(query)
        
        for product in products:
            sku_id = product["sku_id"]
            if sku_id not in seen_ids:
                seen_ids.add(sku_id)
                
                # 检查是否有 3D 模型
                has_model = check_model_exists(sku_id)
                product["has_3d_model"] = has_model
                
                if has_model:
                    model_url = get_model_url(sku_id)
                    product["model_url"] = model_url
                else:
                    product["model_url"] = None
                
                all_products.append(product)
                print(f"  + {product['name'][:40]}... (3D: {has_model})")
        
        if len(all_products) >= target_count:
            break
            
        time.sleep(delay)  # 礼貌延迟
    
    # 只保留有 3D 模型的产品
    products_with_3d = [p for p in all_products if p.get("has_3d_model")]
    
    print(f"\n抓取完成!")
    print(f"  总产品数: {len(all_products)}")
    print(f"  有 3D 模型: {len(products_with_3d)}")
    
    # 限制数量
    result = products_with_3d[:target_count]
    
    # 保存
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump({
            "products": result,
            "total": len(result),
            "source": "IKEA API",
            "country": DEFAULT_COUNTRY
        }, f, ensure_ascii=False, indent=2)
    
    print(f"已保存到: {output_file}")
    return result


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="IKEA Product Scraper")
    parser.add_argument("--output", "-o", default="ikea_products.json", help="输出文件")
    parser.add_argument("--limit", "-l", type=int, default=100, help="目标数量")
    parser.add_argument("--delay", "-d", type=float, default=1.5, help="请求间隔(秒)")
    
    args = parser.parse_args()
    
    scrape_ikea_products(args.output, args.limit, args.delay)
