# IKEA 3DGS Virtual Staging Pipeline

## 概述

自动化处理流程:
1. 抓取 IKEA 产品 (SKU, 图片, 3D 模型)
2. 解析 GLB 尺寸
3. 提取 CLIP 风格向量
4. 3DGS 房间地面检测与校准
5. ATISS 布局生成

## 环境配置 (RunPod)

### 1. 启动 RunPod

```bash
# 选择镜像
- Image: pytorch/pytorch:2.4.0-cuda12.4-cudnn9-runtime

# GPU: RTX 4090
# Disk: 50 GB
```

### 2. 安装依赖

```bash
# 进入容器后
cd /workspace
mkdir -p scripts

# 复制所有脚本文件到 /workspace/scripts/

# 安装 Python 依赖
pip install -r requirements.txt
```

## 使用方法

### 方式 1: 运行完整 Pipeline

```bash
cd /workspace/scripts

# 运行完整流程 (100 个 IKEA 产品)
python main_pipeline.py \
    --limit 100 \
    --room-width 5.0 \
    --room-depth 4.0
```

### 方式 2: 分步执行

```bash
# Step 1: 抓取 IKEA 产品
python main_pipeline.py --step 1 --limit 100

# Step 2: 解析 GLB 尺寸
python main_pipeline.py --step 2

# Step 3: CLIP 风格提取
python main_pipeline.py --step 3

# Step 4: 房间地面检测
python main_pipeline.py --step 4 \
    --room-file /path/to/room.ply \
    --room-output /path/to/room_leveled.ply

# Step 5: 生成布局
python main_pipeline.py --step 5 \
    --room-width 5.0 \
    --room-depth 4.0
```

### 方式 3: 单独运行各脚本

```bash
# 1. IKEA 爬虫
python ikea_scraper.py -o ikea_products.json -l 100

# 2. GLB 尺寸解析
python glb_parser.py -i ikea_products.json -o ikea_products_with_dims.json

# 3. CLIP 风格提取
python clip_embedding.py -i ikea_products_with_dims.json -o ikea_products_final.json

# 4. 3DGS 地面检测
python gs_floor_detector.py /path/to/room.ply -o room_leveled.ply

# 5. ATISS 布局生成
python atiss_layout.py -w 5.0 -d 4.0 -m ikea_products_final.json -o layout.json
```

## 输出文件

| 文件 | 说明 |
|------|------|
| `ikea_products.json` | IKEA 产品列表 |
| `ikea_products_with_dims.json` | 含尺寸信息 |
| `ikea_products_final.json` | 含风格向量 |
| `layout.json` | 家具布局 |
| `room_leveled.ply` | 水平校正后的房间 |

## 数据格式

### IKEA 产品 (JSON)

```json
{
  "sku_id": "10498712",
  "name": "VIMLE 维姆勒",
  "category": "living_room",
  "price": { "num": 599, "currency": "USD" },
  "dimensions": { "width": 2.1, "depth": 0.9, "height": 0.8 },
  "style_embedding": [0.012, -0.938, ...],
  "image_url": "https://...",
  "model_url": "https://..."
}
```

### 房间布局 (JSON)

```json
{
  "room": {
    "width": 5.0,
    "depth": 4.0,
    "height": 2.8,
    "unit": "meter"
  },
  "furniture": [
    {
      "id": 0,
      "category": "bed",
      "position": { "x": 2.5, "y": 0.25, "z": 0.8 },
      "dimensions": { "width": 2.0, "depth": 1.6, "height": 0.5 },
      "rotation": 0,
      "ikea_recommendations": [...]
    }
  ]
}
```

## 注意事项

1. **IKEA API 限流**: 脚本内置 1.5 秒延迟，避免被封
2. **GLB 临时存储**: 下载后立即解析尺寸，然后删除原始文件
3. **GPU 推荐**: CLIP 特征提取建议使用 GPU (RTX 4090)
4. **ATISS**: 当前使用简化布局算法，如需完整 ATISS 功能请参考官方文档

## 故障排除

### 问题: IKEA API 返回空结果

**解决**: 检查网络连接，或等待一段时间后重试

### 问题: GLB 下载失败

**解决**: IKEA 模型 URL 可能已过期，检查网络

### 问题: Open3D 导入失败

**解决**: 
```bash
# 重新安装 Open3D
pip install --upgrade open3d

# 或从源码安装
pip install --no-cache-dir open3d
```

### 问题: CLIP 模型下载慢

**解决**: 使用国内镜像或预先下载模型

## 扩展

- 添加更多 IKEA 搜索关键词
- 自定义家具类别
- 集成更多 3DGS 格式 (.splat, .sog)
- 替换为真实 ATISS 模型

---

**版本**: MVP v1.0  
**单位**: 米 (meter)
