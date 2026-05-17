# 可视化网站说明

网站源码位于：

```text
website/
```

网站用于展示论文实验结果，包括 DLPFC 主实验、方法对比、案例分析、上传 CSV/JSON 文件、数据库保存读取等功能。

## 本地运行

进入网站目录：

```powershell
cd website
npm install
```

启动后端：

```powershell
npm run api
```

另开一个终端启动前端：

```powershell
npm run dev
```

浏览器打开终端显示的地址，通常是：

```text
http://127.0.0.1:5173
```

## 构建静态文件

```powershell
npm run build
```

构建结果会生成在：

```text
website/dist
```

该目录可以上传到宝塔、Nginx 或其他静态网站服务。

## 后端接口

后端文件：

```text
website/server/app.py
```

默认接口地址：

```text
http://127.0.0.1:8787/api/health
```

读取接口公开，保存和删除接口可以通过管理密码保护。部署服务器时建议设置：

```bash
ST_VISUAL_ADMIN_TOKEN='你的管理密码' python3 server/app.py
```

## 数据库说明

SQLite 数据库默认生成在：

```text
website/server/data/st_visual_demo.sqlite3
```

该数据库属于本地运行数据，不建议上传 GitHub，因此仓库里只保留了 `.gitkeep`。

## 上传演示文件

可直接使用：

```text
upload_examples/
```

其中的 JSON/CSV 文件可以上传到网站的“方法对比”页面，用于演示动态切换样本和方法、自动生成分析结论、保存到数据库等功能。

