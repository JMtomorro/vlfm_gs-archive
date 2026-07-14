# 2026-07-12 Clash Verge：持久排除 Tailscale（扩展配置）

## 为什么改这里

不要直接改：

```text
/home/pengpro6000/.local/share/io.github.clash-verge-rev.clash-verge-rev/clash-verge.yaml
```

该文件由 Clash Verge 自动生成，GUI 重载/更新订阅后会被覆盖。

应改：**全局扩展配置**（旧称 Merge），才会持久合并进每次生成的运行配置。

## 谁来改

当前 Mihomo 由 `pengpro6000` 的 Clash Verge 驱动，`sjm` 无权限读写其配置目录。

任选其一：

1. 让 `pengpro6000` 在桌面 GUI 里粘贴下面片段；
2. 或用有 sudo 的账号代改其扩展配置文件后重载。

## GUI 操作步骤（Clash Verge Rev）

1. 用 `pengpro6000` 登录桌面，打开 **Clash Verge**。
2. 左侧进入 **订阅 / Profiles**。
3. 找 **全局扩展**（或任意订阅卡片上右键 → **编辑扩展配置 / Edit Merge**）。
   - v1.7+ 名称是「扩展配置」，不是旧版「Merge」。
4. 把下面 YAML **整段追加/合并进去**（已有同名字段则合并进现有 `tun` / `rules`）。
5. 保存后点 **重载配置 / Reload**。
6. 保持当前 Cursor SSH 会话观察是否断线；另开 GPD 再测一次 SSH。

## 粘贴内容（推荐完整片段）

```yaml
# Tailscale / 实验室局域网：永不进代理
tun:
  route-exclude-address:
    - 100.64.0.0/10          # Tailscale CGNAT
    - fd7a:115c:a1e0::/48    # Tailscale IPv6
    - 192.168.0.0/16         # 实验室局域网
  exclude-interface:
    - tailscale0

rules:
  - IP-CIDR,100.64.0.0/10,DIRECT,no-resolve
  - IP-CIDR,fd7a:115c:a1e0::/48,DIRECT,no-resolve
  - IP-CIDR,192.168.0.0/16,DIRECT,no-resolve
```

说明：

- `route-exclude-address` / `exclude-interface`：从 TUN 自动路由里挖掉 Tailscale，防 SSH 被截获。
- 前置 `DIRECT` 规则：显式代理/规则匹配也不走节点。
- 若扩展配置里已有 `tun:` / `rules:`，把列表项并入即可，不要覆盖掉原有其他字段。

## 若扩展配置合并行为把 rules 整段替换

部分版本对 `rules` 是覆盖而非 prepend。更稳的做法：

1. 全局扩展里**只放 tun 排除**；
2. 订阅卡片右键 → **编辑规则** → 在 **prepend** 里加三条 DIRECT。

仅 tun 的最小可用片段：

```yaml
tun:
  route-exclude-address:
    - 100.64.0.0/10
    - fd7a:115c:a1e0::/48
    - 192.168.0.0/16
  exclude-interface:
    - tailscale0
```

## 改完验收

在算力机（当前 SSH 终端）：

```bash
curl -fsS -x http://127.0.0.1:7897 --connect-timeout 10 \
  -o /dev/null https://www.gstatic.com/generate_204 && echo OUTBOUND_OK || echo OUTBOUND_FAIL
```

在 GPD / Windows 本机（不要在已连上的远程终端里测接入）：

```powershell
ssh -o ConnectTimeout=5 -vvv sjm@100.121.248.108
```

期望：

- Clash 重载后，现有 Cursor `SSH: LAB-GPU` 不断；
- GPD 仍能登录；
- 出站仍 `OUTBOUND_OK`。

## 如何确认排除已生效

有 sudo 时可查运行配置是否含排除项：

```bash
sudo grep -nE 'route-exclude|exclude-interface|100\.64\.0\.0' \
  /home/pengpro6000/.local/share/io.github.clash-verge-rev.clash-verge-rev/clash-verge.yaml
```

应能看到 `100.64.0.0/10` 与 `tailscale0`。
