# 可视化网站

这是论文结果的交互式展示网站，前端使用 React、Vite 和 ECharts，后端使用 Python 标准库和 SQLite。

## 本地运行

先安装前端依赖：

```powershell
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

浏览器打开终端提示的地址，通常是：

```text
http://127.0.0.1:5173
```

## 构建部署

```powershell
npm run build
```

生成的 `dist` 目录可以上传到 Nginx、宝塔或其他静态网站服务。

## 页面功能

- `研究概览`：展示样本数量、平均指标和 DLPFC delta ARI 柱状图。
- `方法流程`：说明论文方法主线、多视图信息和适用边界。
- `DLPFC Atlas`：按样本查看实验指标。
- `方法对比`：支持上传 CSV/JSON，动态识别样本和方法列，自动生成分析结论。
- `案例分析`：展示 151674、151671 和 Human Breast Cancer 的论文图。

## 数据库功能

读取历史数据公开，保存和删除数据建议设置管理密码：

```bash
ST_VISUAL_ADMIN_TOKEN='你的管理密码' python3 server/app.py
```

前端数据库面板中填写相同的管理密码后，即可保存和删除数据。

