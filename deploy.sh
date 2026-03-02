#!/bin/bash
# RunPod 一键部署脚本 - IKEA 3DGS Virtual Staging Pipeline
# 运行方式: bash deploy.sh

set -e

echo "=========================================="
echo "🚀 RunPod 环境部署"
echo "=========================================="

# 检查 Python
echo "📌 检查 Python 版本..."
python3 --version

# 创建虚拟环境
echo "📌 创建虚拟环境..."
python3 -m venv venv
source venv/bin/activate

# 升级 pip
echo "📌 升级 pip..."
pip install --upgrade pip

# 安装依赖
echo "📌 安装 Python 依赖 (这可能需要几分钟)..."
pip install requests beautifulsoup4 lxml
pip install open3d trimesh pygltflib numpy scipy plyfile
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install transformers pillow tqdm pyyaml

# 创建数据目录
echo "📌 创建数据目录..."
mkdir -p data/ikea_data
mkdir -p data/glb_temp
mkdir -p data/output

echo "=========================================="
echo "✅ 环境部署完成!"
echo "=========================================="
echo ""
echo "下一步: 运行完整 pipeline"
echo "  source venv/bin/activate"
echo "  python main_pipeline.py --step 1 --limit 20"
echo ""
