# DefectScope 免费公网部署：Hugging Face Spaces

不用买域名，也不用买 VPS。Hugging Face Spaces 提供免费的 CPU 容器和一个公开的
`*.hf.space` 地址，足够用于当前版本的网页验收。

## 你需要做的

### 1. 注册免费账号

打开 https://huggingface.co/join 注册一个免费账号。不需要信用卡。

### 2. 在本会话完成一次登录授权

在 Claude Code 的输入框里输入（`!` 开头表示在当前环境执行一条终端命令）：

```text
! hf auth login
```

终端会要求粘贴 Access Token。Token 在：

https://huggingface.co/settings/tokens

创建一个有 **Read + Write** 权限的 token，按终端提示粘贴。这个 token 只用于
创建/上传 DefectScope Space；不需要把 token 发到聊天里。

完成后告诉我：

```text
我的 Hugging Face 用户名是：xxxx
```

我会确认登录状态，创建名为 `defectscope` 的 Space，上传项目并等待构建。
最终地址通常类似：

```text
https://<你的用户名>-defectscope.hf.space
```

## 我能做什么

登录完成后我负责：

1. 创建 Docker Space（免费 CPU）；
2. 上传 DefectScope 代码、前端、示例和 SIREN 源文件；
3. 等待构建；
4. 检查 `/health` 和页面；
5. 把最终 `https://...hf.space` 地址发给你。

## 说明

- 免费 Space 属于公共计算资源，空闲后会自动休眠，首次打开可能需要等待唤醒和构建。
- `*.hf.space` 是公网网址，但不是你完全拥有的自定义域名。以后如果需要
  `https://defectscope.com`，再购买域名并绑定到对应托管平台即可。
- 当前版本仍需要候选 CIF/POSCAR/VASP；请先用“加载示例并运行”验收，再测试自己的
  实验 STEM 图和候选结构。
