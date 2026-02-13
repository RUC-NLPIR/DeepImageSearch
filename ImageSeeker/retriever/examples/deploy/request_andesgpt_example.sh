#!/bin/bash

# ============================================================================
# 多模态检索服务 API 请求示例
# ============================================================================
# 演示如何向部署的多模态检索服务发送各种类型的请求
# 支持的查询类型：text（文本）、image_url（图片URL）、image_path（本地图片路径）
# ============================================================================

# 服务地址配置
HOST="localhost"
PORT=51280

echo "=== 多模态检索服务 API 请求示例 ==="
echo ""

# ============================================================================
# 基础检索接口示例 (/search)
# ============================================================================

# ----------------------------------------------------------------------------
# 示例1: 纯文本查询
# ----------------------------------------------------------------------------
echo "示例1: 纯文本查询"
curl -X POST "http://${HOST}:${PORT}/search" \
  -H "Content-Type: application/json" \
  -d '{
    "query": [
      {"type": "text", "content": "天很蓝，海很深"}
    ],
    "top_k": 5
  }'

echo ""
echo ""

# ----------------------------------------------------------------------------
# 示例2: 纯图片URL查询
# ----------------------------------------------------------------------------
echo "示例2: 纯图片URL查询"
curl -X POST "http://${HOST}:${PORT}/search" \
  -H "Content-Type: application/json" \
  -d '{
    "query": [
      {"type": "image_url", "content": "https://ark-project.tos-cn-beijing.volces.com/images/view.jpeg"}
    ],
    "top_k": 5
  }'

echo ""
echo ""

# ----------------------------------------------------------------------------
# 示例3: 图文混合查询（文本+图片URL）
# ----------------------------------------------------------------------------
echo "示例3: 图文混合查询（文本+图片URL）"
curl -X POST "http://${HOST}:${PORT}/search" \
  -H "Content-Type: application/json" \
  -d '{
    "query": [
      {"type": "text", "content": "beautiful landscape"},
      {"type": "image_url", "content": "https://ark-project.tos-cn-beijing.volces.com/images/view.jpeg"}
    ],
    "top_k": 10
  }'

echo ""
echo ""

# ----------------------------------------------------------------------------
# 示例4: 返回查询embedding
# ----------------------------------------------------------------------------
echo "示例4: 返回查询embedding（同时获取检索结果和embedding向量）"
curl -X POST "http://${HOST}:${PORT}/search" \
  -H "Content-Type: application/json" \
  -d '{
    "query": [
      {"type": "text", "content": "夏日海滩风景"}
    ],
    "top_k": 3,
    "return_embedding": true
  }'

echo ""
echo ""

# ============================================================================
# 以下为注释示例，取消注释后可使用
# ============================================================================

# ----------------------------------------------------------------------------
# 示例5: 本地图片路径查询
# ----------------------------------------------------------------------------
# 注意：需要将图片路径替换为实际存在的本地文件路径
# echo "示例5: 本地图片路径查询"
# curl -X POST "http://${HOST}:${PORT}/search" \
#   -H "Content-Type: application/json" \
#   -d '{
#     "query": [
#       {"type": "image_path", "content": "/path/to/your/local/image.jpg"}
#     ],
#     "top_k": 5
#   }'

# echo ""
# echo ""

# ----------------------------------------------------------------------------
# 示例6: 图文混合查询（使用本地图片路径）
# ----------------------------------------------------------------------------
# echo "示例6: 图文混合查询（文本+本地图片）"
# curl -X POST "http://${HOST}:${PORT}/search" \
#   -H "Content-Type: application/json" \
#   -d '{
#     "query": [
#       {"type": "text", "content": "beautiful landscape"},
#       {"type": "image_path", "content": "/path/to/your/local/image.jpg"}
#     ],
#     "top_k": 10
#   }'

# echo ""
# echo ""

# ----------------------------------------------------------------------------
# 示例7: 多模态复杂查询（混合多种类型）
# ----------------------------------------------------------------------------
# echo "示例7: 多模态复杂查询（文本+图片URL+本地图片）"
# curl -X POST "http://${HOST}:${PORT}/search" \
#   -H "Content-Type: application/json" \
#   -d '{
#     "query": [
#       {"type": "text", "content": "类似这样的风景"},
#       {"type": "image_url", "content": "https://example.com/image1.jpg"},
#       {"type": "image_path", "content": "/path/to/image2.jpg"}
#     ],
#     "top_k": 5,
#     "return_embedding": false
#   }'

# echo ""
# echo ""

# ============================================================================
# 子集检索接口示例 (/search_subset)
# ============================================================================
# 在指定的photo_id列表中进行检索

# ----------------------------------------------------------------------------
# 示例8: 子集检索（在指定photo_id范围内检索）
# ----------------------------------------------------------------------------
# 注意：需要将photo_id替换为实际存在的ID
# echo "示例8: 子集检索（在指定photo_id范围内检索）"
# curl -X POST "http://${HOST}:${PORT}/search_subset" \
#   -H "Content-Type: application/json" \
#   -d '{
#     "query": [
#       {"type": "text", "content": "美丽的风景照片"}
#     ],
#     "subset_photo_ids": [
#       "photo_001",
#       "photo_002",
#       "photo_123",
#       "photo_456"
#     ],
#     "top_k": 3,
#     "return_embedding": false
#   }'

# echo ""
# echo ""

echo "=== 请求完成 ==="
echo ""
echo "提示："
echo "  - /search: 基础检索接口，在整个索引库中检索"
echo "  - /search_subset: 子集检索接口，在指定的photo_id列表中检索"
echo "  - 支持的查询类型: text, image_url, image_path"
echo "  - 可以混合使用多种查询类型"
echo "  - 设置 return_embedding=true 可以同时返回查询的embedding向量"
echo ""
