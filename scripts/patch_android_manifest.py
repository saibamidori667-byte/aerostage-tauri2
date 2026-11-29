#!/usr/bin/env python3
"""
配置 Tauri 2 Android 工程的 AndroidManifest.xml 与 network_security_config.xml：
1. 开启横竖屏无缝切换（fullSensor + configChanges，不重建 WebView 与音频上下文）
2. 放行局域网明文 HTTP 通信（usesCleartextTraffic="true" + network_security_config.xml），
   确保手机可直接连接家里 RTX 4060 电脑（如 http://192.168.1.100:8765）与本地服务。
3. 确保 INTERNET / ACCESS_NETWORK_STATE 权限完整。
"""
import os
import re
import sys

NETWORK_SECURITY_XML = """<?xml version="1.0" encoding="utf-8"?>
<network-security-config>
    <!-- 允许局域网 RTX 4060 / 本地推理服务端明文 HTTP 直连（支持任意 192.168.x.x / 10.x.x.x / 172.16.x.x 网段） -->
    <base-config cleartextTrafficPermitted="true">
        <trust-anchors>
            <certificates src="system" />
            <certificates src="user" />
        </trust-anchors>
    </base-config>
    <domain-config cleartextTrafficPermitted="true">
        <domain includeSubdomains="true">localhost</domain>
        <domain includeSubdomains="true">127.0.0.1</domain>
        <domain includeSubdomains="true">10.0.2.2</domain>
        <domain includeSubdomains="true">tauri.localhost</domain>
    </domain-config>
</network-security-config>
"""


def patch_android_main_dir(android_main_dir: str) -> None:
    manifest_path = os.path.join(android_main_dir, "AndroidManifest.xml")
    if not os.path.isfile(manifest_path):
        print(f"[WARN] 未找到 AndroidManifest.xml: {manifest_path}")
        return

    # 1. 写入 res/xml/network_security_config.xml
    xml_dir = os.path.join(android_main_dir, "res", "xml")
    os.makedirs(xml_dir, exist_ok=True)
    nsc_path = os.path.join(xml_dir, "network_security_config.xml")
    with open(nsc_path, "w", encoding="utf-8") as f:
        f.write(NETWORK_SECURITY_XML)
    print(f"[OK] 已写入 {nsc_path}")

    with open(manifest_path, "r", encoding="utf-8") as f:
        xml = f.read()

    # 2. 确保网络权限存在
    for perm in (
        "android.permission.INTERNET",
        "android.permission.ACCESS_NETWORK_STATE",
    ):
        if perm not in xml:
            xml = xml.replace(
                "<application",
                f'    <uses-permission android:name="{perm}" />\n    <application',
                1,
            )

    # 3. 在 <application ...> 中放行明文 HTTP 与自定义 networkSecurityConfig
    def patch_application_tag(match: re.Match) -> str:
        tag = match.group(0)
        if "android:usesCleartextTraffic=" in tag:
            tag = re.sub(
                r'android:usesCleartextTraffic="[^"]*"',
                'android:usesCleartextTraffic="true"',
                tag,
            )
        else:
            tag = tag.replace(
                "<application",
                '<application\n        android:usesCleartextTraffic="true"',
                1,
            )
        if "android:networkSecurityConfig=" in tag:
            tag = re.sub(
                r'android:networkSecurityConfig="[^"]*"',
                'android:networkSecurityConfig="@xml/network_security_config"',
                tag,
            )
        else:
            tag = tag.replace(
                "<application",
                '<application\n        android:networkSecurityConfig="@xml/network_security_config"',
                1,
            )
        return tag

    xml = re.sub(r"<application\b[^>]*>", patch_application_tag, xml, count=1, flags=re.S)

    # 4. 配置横竖屏无缝切换（不销毁 WebView）
    if "android:screenOrientation=" not in xml:
        xml = xml.replace("<activity", '<activity android:screenOrientation="fullSensor"', 1)
    if "android:configChanges=" in xml:
        xml = re.sub(
            r'android:configChanges="[^"]*"',
            'android:configChanges="orientation|keyboardHidden|keyboard|screenSize|locale|smallestScreenSize|screenLayout|uiMode|density"',
            xml,
            count=1,
        )

    with open(manifest_path, "w", encoding="utf-8") as f:
        f.write(xml)
    print(f"[OK] 已更新 {manifest_path}（横竖屏无缝旋转 + 局域网 HTTP 明文放行）")


if __name__ == "__main__":
    target = (
        sys.argv[1]
        if len(sys.argv) > 1
        else os.path.join("src-tauri", "gen", "android", "app", "src", "main")
    )
    patch_android_main_dir(target)
