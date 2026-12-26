# 零费用公网部署：GitHub + Render Free

不买域名、不买 VPS 时，当前最现实的路线是 **Render 免费 Web Service**。
它不需要信用卡，但需要一个免费的 GitHub 账号；最终提供类似
`https://defectscope.onrender.com` 的公网地址。

免费额度：约 512 MB 内存、0.1 vCPU、自动休眠。适合小示例验收；9 万原子
的大体系可能会内存不足或非常慢。若以后需要稳定运行，再考虑 VPS。

## 1. 注册 GitHub 并添加部署公钥

1. 打开 https://github.com 注册/登录免费账号。
2. 打开 https://github.com/settings/keys
3. 点击 **New SSH key**，Title 随便填（例如 `defectscope-deploy`），
   Key 粘贴下面这一整行：

```text
ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOEbexCafAzZ/XBwCrRJUYyGnISxq9RES2Tc6ze5+oVt defectscope-vps-deploy
```

4. 新建一个 **public** 仓库，名字建议 `defectscope`（空仓库即可）。
5. 把仓库地址（例如 `git@github.com:你的用户名/defectscope.git`）告诉我。
   我会把 DefectScope 代码推上去，不需要你上传文件。

## 2. 注册 Render

1. 打开 https://render.com
2. 用邮箱注册一个免费账号（不需要信用卡）。
3. 登录后选择 **New → Blueprint** 或 **New → Web Service**。
4. 连接你的 GitHub 仓库 `defectscope`。
5. 如果选择 Blueprint，仓库里的 `render.yaml` 会自动创建免费 Docker 服务；
   如果选择 Web Service，请设置：
   - Runtime：Docker
   - Instance Type：Free
   - Health Check Path：`/health`
   - 环境变量：
     - `SIREN_PATH=/app/vendor/siren/src`
     - `DEFECTSCOPE_RUNS=/data/runs`
6. 点击 Deploy，等待构建。
7. Render 完成后会显示 `https://<服务名>.onrender.com`，把它发给我或直接打开。

## 说明

- Render 免费实例 15 分钟无访问会休眠，第一次打开需要等待唤醒。
- 没有持久化磁盘：实例重启后 `runs/` 记录会丢失。
- 512 MB 内存只适合验收/小图；如果 SIREN 在 Render 上内存不足，可以换
  Streamlit Community Cloud 或以后迁移到 VPS。
- 这是一条真正的公网地址，但不是自定义域名。以后想用 `defectscope.com`
  再购买域名或使用免费的 DuckDNS 子域名。
