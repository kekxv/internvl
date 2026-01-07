# Intern-VL

一个基于 Flask 的图像理解服务，使用 Qwen-VL 模型进行图像分析，支持从 ModelScope 或 HuggingFace 下载模型，提供 RESTful API 接口进行图像分析和描述。

An image understanding service based on Flask, using Qwen-VL model for image analysis, supporting model downloads from ModelScope or HuggingFace, providing RESTful API interface for image analysis and description.

## 功能特点 | Features

- 🤖 使用强大的 Qwen3-VL-4B-Instruct 模型 (Powered by Qwen3-VL-4B-Instruct model)
- 🎨 支持 Z-Image-Turbo 文生图模型 (Support Z-Image-Turbo text-to-image model)
- 支持从多个来源下载模型 (Support model downloads from multiple sources)
  - ModelScope
  - HuggingFace
- 🌐 RESTful API 接口 (RESTful API interface)
- 🖼️ 支持批量图片处理 (Support batch image processing)
- 🔄 自动设备管理 (Automatic device management)
- 📝 自定义提示词支持 (Custom prompt support)

## 环境要求 | Requirements

- Python 3.8+
- CUDA (推荐 | Recommended) 或 CPU
- 依赖包 | Dependencies:
  ```plaintext
  accelerate>=1.6.0
  Flask>=3.1.0
  modelscope>=1.25.0
  diffusers (用于图像生成 | for image generation)
  pillow>=11.2.1
  torch>=2.7.0
  transformers (最新版 | Latest version)
  ```

## 安装 | Installation

1. 克隆仓库 | Clone the repository
```bash
git clone https://github.com/kekxv/internvl.git
cd internvl
```

2. 安装依赖 | Install dependencies
```bash
pip install -r requirements.txt
```

## 使用方法 | Usage

### 启动服务 | Start the service

```bash
# 设置模型后端 | Set model backend
export MODEL_BACKEND="modelscope"  # 或者 | or "huggingface"

# 启动服务 | Start service
python app.py
```

> 注意：在 macOS 上默认使用 8080 端口，其他系统使用 5000 端口。
> 
> Note: Default port is 8080 on macOS, 5000 on other systems.

### API 接口 | API Interface

#### 图像分析接口 | Image Analysis Endpoint

- **URL**: `/infer`
- **方法 | Method**: POST
- **内容类型 | Content Type**: application/json

请求体格式 | Request Body Format:
```json
{
    "images": [
        "图片URL1",
        "图片URL2"
    ],
    "prompt": "描述一下图片"
}
```

示例请求 | Example Request:
```bash
curl -s -X POST -H "Content-Type: application/json" \
-d '{
    "images": [
        "https://example.com/image1.jpg",
        "https://example.com/image2.jpg"
    ],
    "prompt": "描述这些图片的内容"
}' \
http://127.0.0.1:5000/infer | jq -r
```

#### OpenAI 兼容聊天接口 | OpenAI Compatible Chat Endpoint

- **URL**: `/v1/chat/completions`
- **方法 | Method**: POST
- **内容类型 | Content Type**: application/json

请求体格式 | Request Body Format (兼容 OpenAI API):
```json
{
    "model": "internvl",
    "messages": [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "描述这张图片"},
                {"type": "image_url", "image_url": {"url": "https://example.com/image.jpg"}}
            ]
        }
    ]
}
```

示例请求 | Example Request:
```bash
curl -s -X POST -H "Content-Type: application/json" \
-d '{
    "model": "internvl",
    "messages": [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What is in this image?"},
                {"type": "image_url", "image_url": {"url": "https://example.com/image.jpg"}}
            ]
        }
    ]
}' \
http://127.0.0.1:5000/v1/chat/completions | jq -r
```

#### OpenAI 兼容图像生成接口 | OpenAI Compatible Image Generation Endpoint

- **URL**: `/v1/images/generations`
- **方法 | Method**: POST
- **内容类型 | Content Type**: application/json

请求体格式 | Request Body Format (兼容 OpenAI DALL-E API):
```json
{
    "prompt": "A beautiful sunset over mountains",
    "n": 1,
    "size": "1024x1024",
    "model": "z-image-turbo"
}
```

示例请求 | Example Request:
```bash
curl -X POST http://127.0.0.1:5000/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "A beautiful sunset over mountains",
    "n": 1,
    "size": "1024x1024"
  }' | jq -r
```

## 错误处理 | Error Handling

服务会返回标准的 HTTP 状态码：
The service returns standard HTTP status codes:

- 200: 成功 | Success
- 400: 请求格式错误 | Bad Request
- 500: 服务器内部错误 | Internal Server Error
- 503: 服务不可用 | Service Unavailable

## 许可证 | License

本项目采用 MIT 许可证。详见 LICENSE 文件。
This project is licensed under the MIT License. See the LICENSE file for details.
