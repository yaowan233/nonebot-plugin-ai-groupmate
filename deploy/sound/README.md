# Sound 创作服务

需要 Linux、Python 3.11 以上、已登录 ChatGPT 的 Codex CLI（验证版本为 0.174.0），以及可用的 Sound 插件。此服务和 Bot 分开运行，使用 [Codex App Server](https://learn.chatgpt.com/docs/app-server) 在空白临时会话中调用 Sound。只开放原创纯音乐、音效和环境声的生成、结果查询。群内文字转语音配置不变。

## 运行

1. 给服务准备独立的非特权用户和持久化的主目录。在该用户下完成 [Codex 设备登录](https://learn.chatgpt.com/docs/auth)，登录凭据仅保存在该主目录。确保 Codex 可用 Sound。
2. 把 Bot 数据目录下的 `sound` 子目录挂载到服务的 `/ipc`，只让服务用户和 Bot 可访问。服务以 0600 权限创建 Unix 套接字，Bot 要用相同 UID 或容器内的 root 访问。无需开放 TCP 端口。两个容器只共享这一个子目录。
3. 在服务环境里设置 `CODEX_BIN` 为 Codex 可执行文件的绝对路径，默认 `/opt/sound/codex`。运行 `python -IBu service.py`。启动时会检查插件权限，日志出现 `Sound connector verified` 表示已就绪。
4. Bot 需要启用 `agent_file_tools_enabled`。安装服务后新对话会自动发现套接字。自主创作沿用现有群内探索或公开研究开关，分享需要原有的群权限、时机判断和版本确认。停用时停止服务并移除遗留的 `service.sock`。

## 用量和可见范围

- 请求只向 Sound 提交声音描述和时长，使用登录账号的额度。描述和作品可能出现在该账号的 Sound 历史里。不要加入个人资料、原始聊天或敏感信息。
- 每轮最多生成一件，每段 1–30 秒。所有账号共享一个串行队列，默认滚动 24 小时最多受理 300 秒，可通过服务环境变量 `SOUND_DAILY_SECONDS` 调整。已经提交但结果不明的任务不自动重做。
- 服务将任务状态、原始 WAV 和配套的续作文件保存在 `~/clips`，启动及新任务入队时清理超过 90 天的记录。Bot 仅能取回 WAV。群工作区使用原有的 24 小时和容量限制。主动作品保留在项目范围内，分享后才导出群工作区副本。
- 每件声音作品用 `kind`、`description`、`seconds` 描述。仅从已确认的 Sound 结果提供试听，历史音符草稿不会被自动合成或重发。
