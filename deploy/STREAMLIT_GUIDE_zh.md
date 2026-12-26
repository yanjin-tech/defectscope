# 零费用部署：Streamlit Community Cloud

这条路线不需要 VPS、不需要域名、不需要信用卡。只需要一个免费 GitHub 账号。

## 已经准备好的仓库

- GitHub：`https://github.com/yanjin-tech/defectscope`
- 入口：`app.py`
- 依赖：`requirements.txt`
- 示例：`examples/simple_cubic_projection.png` + `examples/simple_cubic.cif`

## 部署步骤

1. 打开 https://share.streamlit.io
2. 用 GitHub 账号登录并授权 Streamlit 读取仓库。
3. 点击 **Create app** / **New app**。
4. 选择：
   - Repository：`yanjin-tech/defectscope`
   - Branch：`main`
   - Main file path：`app.py`
5. 点击 **Deploy**。
6. 等待安装依赖和构建。
7. 构建完成后会得到类似下的公网地址：
   `https://<app-name>.streamlit.app`

## 说明

- 免费公开应用不需要信用卡；长期无访问会休眠，首次打开需要等待唤醒。
- Streamlit Cloud 免费内存通常高于 Render Free，更适合本项目的 Python 依赖。
- 运行示例会调用 SIREN；首次运行可能较慢。
- 当前网页由系统按化学式自动生成 3D 候选（PyXtal baseline）；若填写空间群会更聚焦。
