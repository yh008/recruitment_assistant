FROM python:3.11-slim

WORKDIR /app

# 替换为阿里云 Debian 镜像（Trixie 版本）
RUN sed -i 's|http://deb.debian.org/debian|https://mirrors.aliyun.com/debian|g' /etc/apt/sources.list.d/debian.sources

# ★ 新增这行：pip 换成阿里云镜像
RUN pip config set global.index-url https://mirrors.aliyun.com/pypi/simple/

# 安装系统依赖（PDF处理需要）
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# 复制依赖文件
COPY requirements.txt .

# 安装 Python 依赖
RUN pip install --no-cache-dir -r requirements.txt

# 复制项目代码
COPY . .

# 创建 data 目录
RUN mkdir -p data/resume_samples

# 暴露端口
EXPOSE 8000 7860

# 启动命令
CMD ["python", "run.py"]