# DefectScope 上线：零基础操作步骤

你只需要在浏览器里买域名、买 VPS、添加 SSH 公钥和加一条 DNS 记录；不需要登录服务器，也不需要运行命令行。服务器上的 Docker、HTTPS、DefectScope 部署由我完成。

## 0. 准备什么

需要两样东西：

1. 一个域名，例如 `defectscope.com` 或 `defectscope.tech`；
2. 一台公网 VPS（Ubuntu 22.04/24.04，建议 2 vCPU、4 GB 内存、40 GB 磁盘以上；需要公网 IPv4）。

> 重要：如果把 VPS 放在中国大陆，域名对外提供 80/443 网站通常需要 ICP 备案。第一次验收建议买 **香港、新加坡或日本** 的 VPS，不需要 ICP 备案。中国大陆机房可以等验收后再迁移。

## 1. 买域名

可以在阿里云、腾讯云、Cloudflare Registrar、Namecheap 等注册商购买。买完后确认你能进入 **DNS 解析 / DNS 管理** 页面。

建议先用一个短域名，例如：

- `defectscope.com`
- `defectscope.cn`
- `defectscope.tech`

如果域名已经被占，换一个即可。域名本身需要你的账号和付款，我无法替你购买。

## 2. 买 VPS

推荐选择：

- 阿里云/腾讯云的 **香港轻量应用服务器**；或者
- Vultr、DigitalOcean、Linode 等海外 VPS。

配置建议：

- 系统：Ubuntu 22.04 LTS 或 24.04 LTS；
- CPU：2 核以上；
- 内存：4 GB 以上（8 GB 更稳）；
- 磁盘：40 GB 以上；
- 网络：公网 IPv4；
- 防火墙/安全组：放行 TCP 22、80、443。

购买后你会得到：

- VPS 公网 IP；
- SSH 登录用户名（可能是 `root`、`ubuntu` 或其他）；
- 控制台里“SSH Key / 密钥对”的管理入口。

## 3. 添加 SSH 公钥

我生成了一把只用于这次部署的密钥。请在 VPS 控制台的 **SSH Key / 密钥对** 页面导入下面这一整行（这是公钥，不是密码；可以公开发送）：

```text
ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOEbexCafAzZ/XBwCrRJUYyGnISxq9RES2Tc6ze5+oVt defectscope-vps-deploy
```

导入后，创建/绑定 VPS 时选择这个密钥。如果你已经买了 VPS，通常可以在控制台的“绑定密钥 / 重置登录方式”里添加它。

不要把私钥内容发给我。部署时我使用本机保存的对应私钥。

## 4. 配置 DNS

在域名注册商的 DNS 管理页面添加一条 A 记录：

| 字段 | 填写 |
|---|---|
| 记录类型 | A |
| 主机记录 | `@`（使用根域名）或 `defectscope`（使用子域名） |
| 记录值 | 你的 VPS 公网 IPv4 |
| TTL | 300 或 600 |

例如：

- 想让网站是 `https://defectscope.com`，主机记录填 `@`；
- 想让网站是 `https://defectscope.yourdomain.com`，主机记录填 `defectscope`。

如果使用 Cloudflare DNS，**第一次先关闭橙色云朵（设为 DNS only / 灰云）**，避免代理影响 HTTPS 证书申请。

DNS 生效通常需要几分钟到几十分钟。

## 5. 把这些信息发给我

请发：

```text
域名：
VPS 公网 IP：
SSH 用户名：
VPS 系统（Ubuntu 22.04/24.04/其他）：
SSH 公钥是否已添加：是/否
网站是否公开：公开 / 加访问口令
```

不要发密码或私钥。公钥已经在上面的步骤里添加。

## 6. 我来做什么

收到信息后，我会：

1. 测试 SSH 连接；
2. 在 VPS 上安装/检查 Docker；
3. 上传 DefectScope 项目；
4. 写入你的域名配置；
5. 启动 FastAPI 和 Caddy；
6. 让 Caddy 自动申请 HTTPS 证书；
7. 验证 `https://你的域名/health` 和网页；
8. 把最终网址发给你验收。

## 7. 你验收什么

打开网址后：

1. 点击“加载示例并运行”，确认候选结构、SIREN 结果能显示；
2. 上传你自己的实验 STEM 图片和候选 CIF，确认能走完整链路；
3. 如果页面报错或结果不对，直接把浏览器里的结果或截图发给我。

## 常见问题

**我能用国内 VPS 吗？**
可以，但大陆机房对域名网站通常要求 ICP 备案，首次验收不建议。先用香港/新加坡，之后再迁移。

**买域名/VPS 要花多少钱？**
以服务商页面为准；域名通常按年付费，VPS 通常按月或按小时计费。你使用自己的账号购买。

**我不会用 Linux，需要登录服务器吗？**
不需要。你只需要操作网页控制台和 DNS 页面；服务器由我通过 SSH 操作。

**为什么不能直接用现在的 127.0.0.1 地址？**
`127.0.0.1` 只表示本机访问，不是公网域名。要让别人从浏览器访问，必须有公网 IP、域名和 HTTPS。
