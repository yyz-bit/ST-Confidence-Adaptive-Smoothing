# ST 可视化网站后端

后端使用 Python 标准库 + SQLite，不需要额外框架。

## 本地启动

```powershell
cd C:\Users\13617\PycharmProjects\sp_CLUE\st_visual_demo
python server\app.py
```

默认地址：

```text
http://127.0.0.1:8787/api/health
```

数据库文件默认保存到：

```text
server\data\st_visual_demo.sqlite3
```

## 访问控制

读取接口公开：

- `GET /api/health`
- `GET /api/datasets`
- `GET /api/datasets/{id}`

写入接口需要管理密码：

- `POST /api/datasets`
- `DELETE /api/datasets/{id}`

服务器需要设置环境变量：

```text
ST_VISUAL_ADMIN_TOKEN=你的管理密码
```

前端会在数据库面板里提供“管理密码”输入框，输入后保存到浏览器本地，用于保存和删除数据。

