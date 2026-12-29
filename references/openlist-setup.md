# OpenList 安装与百度网盘只读挂载指南

`learning-notes` 内置了零第三方依赖的 OpenList WebDAV + REST API 客户端，可浏览、搜索并按需下载百度网盘里的课程视频与字幕文件（支持离线时自动拉起、用完自动关闭）。

不需要百度网盘来源时可跳过本指南。

## 1. 下载安装 OpenList

从官方发布页下载对应平台压缩包并解压到固定目录（例如 `~/tools/openlist/`）：

- 发布页：`https://github.com/OpenListTeam/OpenList/releases`
- Windows 提示：若 `Expand-Archive` 报错，可用系统自带 `tar.exe -xf openlist-windows-amd64.zip -C <目录>`。

## 2. 首次启动与初始化管理员

在 OpenList 目录运行：

```bash
./openlist start        # Windows: .\openlist.exe start
```

浏览器打开 `http://127.0.0.1:5244`，按初始化向导创建管理员账号和密码（停止命令为 `./openlist stop`）。

## 3. 获取百度网盘 `refresh_token`

1. 访问 `https://api.oplist.org/`
2. 选择 **百度网盘**，勾选使用 OpenList 提供的参数并点击获取 Token
3. 扫码授权后复制返回的 `refresh_token`

## 4. 在 OpenList 后台挂载百度网盘

1. 登录 `http://127.0.0.1:5244` → **管理 → 存储 → 添加**
2. 填写关键字段：
   - **驱动**：`百度网盘`（`BaiduNetdisk`）
   - **挂载路径**：`/`（若填子路径如 `/baidu`，须在 `.env` 同步配置 `OPENLIST_MOUNT_PREFIX=/baidu`）
   - **刷新令牌**：粘贴上一步的 `refresh_token`
   - **WebDAV 策略**：选择 **本地代理（Native proxy）**
3. 保存后确认存储状态为 `work`

## 5. 配置受限只读 WebDAV 账号（推荐）

在 **管理 → 用户 → 添加** 创建一个专供笔记工具使用的子账号：

- **基本路径**：限定到存放课程/学习资料的目录（隔离其他私人文件）
- **权限**：仅勾选 **WebDAV 读取**（无需上传或删除权限）

## 6. 配置 `.env` 凭据

将以下配置写入 `~/.openlist.env` 或 `~/.config/learning-notes/.env`（切勿提交进仓库）：

```env
OPENLIST_URL=http://127.0.0.1:5244
OPENLIST_USER=你的用户名
OPENLIST_PASS=你的密码
OPENLIST_MOUNT_PREFIX=
OPENLIST_BIN=/path/to/openlist
```

## 7. 验证连通性

```bash
python scripts/ln_cli.py doctor
python scripts/ln_cli.py fetch "baidu-netdisk:/" --list-files
```
