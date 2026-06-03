# Git 上传说明

如果要把本文件夹提交到新的 GitHub 仓库，可以按下面步骤操作。

## 1. 进入整理好的文件夹

```powershell
cd C:\Users\13617\PycharmProjects\sp_CLUE\ST-Adaptive-PostSmooth-Toolkit
```

## 2. 初始化 Git

```powershell
git init
git add .
git commit -m "Initial thesis code and visualization toolkit"
```

## 3. 连接 GitHub 新仓库

把下面地址替换成你自己的新仓库地址：

```powershell
git branch -M main
git remote add origin https://github.com/你的用户名/ST-Adaptive-PostSmooth-Toolkit.git
git push -u origin main
```

## 4. 不建议上传的内容

以下文件不建议上传到 GitHub：

- 原始空间转录组数据，例如 `.h5ad`。
- 大型模型权重，例如 `.pt`、`.pth`。
- 缓存 embedding，例如 `.npy`、`.npz`。
- 本地运行生成的 SQLite 数据库，例如 `.sqlite3`。
- `node_modules`、`dist` 以及本地网页工程目录。
- 包含密码、服务器地址、密钥的 `.env` 文件。

这些内容已经在 `.gitignore` 中排除。
