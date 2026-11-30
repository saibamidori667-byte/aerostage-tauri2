#!/usr/bin/env python3
"""
配置 Tauri 2 Android 工程的 AndroidManifest.xml、network_security_config.xml
以及零外部依赖的原生 Kotlin 能力模块：
1. 横竖屏无缝切换（fullSensor + configChanges，支持 JS 锁定/解锁自动旋转）
2. 放行局域网明文 HTTP 通信（usesCleartextTraffic="true" + network_security_config.xml）
3. AI 解析后台保活前台服务（AeroStageKeepAliveService：Foreground Service + PARTIAL_WAKE_LOCK + 实时进度通知）
4. 原生桥接（AeroStageNativeBridge -> window.AeroStageAndroid）：
   - 屏幕自动旋转开关（ActivityInfo.SCREEN_ORIENTATION_*）
   - 后台保活启动/进度更新/停止 + 防息屏 FLAG_KEEP_SCREEN_ON
   - 一键跳转系统「忽略电池优化」设置页
   - 通知栏 / 锁屏 MediaSession 媒体播放控制（播放/暂停/上一曲/下一曲/进度）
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

REQUIRED_PERMISSIONS = (
    "android.permission.INTERNET",
    "android.permission.ACCESS_NETWORK_STATE",
    "android.permission.WAKE_LOCK",
    "android.permission.FOREGROUND_SERVICE",
    "android.permission.FOREGROUND_SERVICE_DATA_SYNC",
    "android.permission.FOREGROUND_SERVICE_MEDIA_PLAYBACK",
    "android.permission.POST_NOTIFICATIONS",
    "android.permission.REQUEST_IGNORE_BATTERY_OPTIMIZATIONS",
)

KEEP_ALIVE_SERVICE_KT = """package __PACKAGE__

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import android.os.PowerManager

/**
 * AI 分轨/扒谱期间运行的 Android 前台保活服务（dataSync）+ PARTIAL_WAKE_LOCK。
 * 确保锁屏或切换至其他 App 时 Rust 后台 4060 网络请求与本地 ONNX 解析持续执行不被系统杀掉。
 */
class AeroStageKeepAliveService : Service() {

    companion object {
        const val CHANNEL_ID = "aerostage_analysis_keepalive"
        const val NOTIFICATION_ID = 40601
        const val ACTION_START = "com.aerostage.piano3d.action.KEEPALIVE_START"
        const val ACTION_UPDATE = "com.aerostage.piano3d.action.KEEPALIVE_UPDATE"
        const val ACTION_STOP = "com.aerostage.piano3d.action.KEEPALIVE_STOP"
        const val EXTRA_TITLE = "title"
        const val EXTRA_DESC = "desc"
        const val EXTRA_PERCENT = "percent"
        @Volatile
        var isRunning: Boolean = false
    }

    private var wakeLock: PowerManager.WakeLock? = null
    private var currentTitle: String = "AeroStage 3D · AI 后台解析中"

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        ensureChannel()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        val action = intent?.action ?: ACTION_START
        if (action == ACTION_STOP) {
            isRunning = false
            releaseWakeLock()
            try {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.N) {
                    stopForeground(STOP_FOREGROUND_REMOVE)
                } else {
                    @Suppress("DEPRECATION")
                    stopForeground(true)
                }
            } catch (_: Throwable) {
            }
            stopSelf()
            return START_NOT_STICKY
        }

        val title = intent?.getStringExtra(EXTRA_TITLE)?.takeIf { it.isNotBlank() } ?: currentTitle
        val desc = intent?.getStringExtra(EXTRA_DESC)?.takeIf { it.isNotBlank() } ?: "正在执行音频分离与高精度扒谱..."
        val pct = (intent?.getIntExtra(EXTRA_PERCENT, 0) ?: 0).coerceIn(0, 100)
        currentTitle = title

        acquireWakeLock()
        val notification = buildNotification(title, desc, pct)
        try {
            if (action == ACTION_UPDATE && isRunning) {
                val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
                nm.notify(NOTIFICATION_ID, notification)
            } else if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                startForeground(
                    NOTIFICATION_ID,
                    notification,
                    ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC
                )
                isRunning = true
            } else {
                startForeground(NOTIFICATION_ID, notification)
                isRunning = true
            }
        } catch (_: Throwable) {
            // 某些定制 ROM 拒绝通知权限时仍保持 WakeLock，避免崩溃
        }
        return START_NOT_STICKY
    }

    override fun onDestroy() {
        isRunning = false
        releaseWakeLock()
        super.onDestroy()
    }

    private fun acquireWakeLock() {
        try {
            val wl = wakeLock
            if (wl != null && wl.isHeld) return
            val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
            val lock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "AeroStage3D:AnalysisWakeLock")
            lock.setReferenceCounted(false)
            // 最长持有 30 分钟防泄漏兜底，解析结束或失败会立即释放
            lock.acquire(30L * 60L * 1000L)
            wakeLock = lock
        } catch (_: Throwable) {
        }
    }

    private fun releaseWakeLock() {
        try {
            wakeLock?.let {
                if (it.isHeld) it.release()
            }
        } catch (_: Throwable) {
        } finally {
            wakeLock = null
        }
    }

    private fun ensureChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
            val existing = nm.getNotificationChannel(CHANNEL_ID)
            if (existing == null) {
                val ch = NotificationChannel(
                    CHANNEL_ID,
                    "AI 分轨与扒谱后台保活",
                    NotificationManager.IMPORTANCE_LOW
                )
                ch.description = "在锁屏或切换应用时保持 4060 远程传输与本地 AI 解析不中断"
                ch.setShowBadge(false)
                nm.createNotificationChannel(ch)
            }
        }
    }

    private fun buildNotification(title: String, desc: String, pct: Int): Notification {
        val launchIntent = packageManager.getLaunchIntentForPackage(packageName)?.apply {
            flags = Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP
        }
        val piFlags = PendingIntent.FLAG_UPDATE_CURRENT or
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.M) PendingIntent.FLAG_IMMUTABLE else 0
        val contentPi = if (launchIntent != null) {
            PendingIntent.getActivity(this, 100, launchIntent, piFlags)
        } else {
            null
        }

        val iconRes = applicationInfo.icon.takeIf { it != 0 } ?: android.R.drawable.ic_media_play
        val builder = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            Notification.Builder(this, CHANNEL_ID)
        } else {
            @Suppress("DEPRECATION")
            Notification.Builder(this)
        }
        builder
            .setSmallIcon(iconRes)
            .setContentTitle(title)
            .setContentText(if (pct > 0) "$desc ($pct%)" else desc)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setProgress(100, pct, pct <= 0)
        if (contentPi != null) {
            builder.setContentIntent(contentPi)
        }
        return builder.build()
    }
}
"""

NATIVE_BRIDGE_KT = """package __PACKAGE__

import android.Manifest
import android.annotation.SuppressLint
import android.app.Activity
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.ActivityInfo
import android.content.pm.PackageManager
import android.media.MediaMetadata
import android.media.session.MediaSession
import android.media.session.PlaybackState
import android.net.Uri
import android.os.Build
import android.os.PowerManager
import android.provider.Settings
import android.view.WindowManager
import android.webkit.JavascriptInterface
import android.webkit.WebView

/**
 * 暴露给 WebView 的原生 Android 系统桥接对象 `window.AeroStageAndroid`（零第三方库依赖）：
 * - 屏幕自动旋转开关
 * - AI 解析期间前台服务保活 + 防息屏
 * - 系统「忽略电池优化」一键跳转
 * - 通知栏 / 锁屏 MediaSession 媒体播放控件
 */
class AeroStageNativeBridge(
    private val activity: Activity,
    private val webView: WebView
) {
    companion object {
        private const val MEDIA_CHANNEL_ID = "aerostage_media_controls"
        private const val MEDIA_NOTIF_ID = 40602
        private const val ACTION_MEDIA_PREV = "com.aerostage.piano3d.media.PREV"
        private const val ACTION_MEDIA_TOGGLE = "com.aerostage.piano3d.media.TOGGLE"
        private const val ACTION_MEDIA_NEXT = "com.aerostage.piano3d.media.NEXT"
        private const val REQ_POST_NOTIF = 40609
    }

    private var mediaSession: MediaSession? = null
    private var mediaReceiverRegistered = false
    private var lastTitle: String = "AeroStage 3D"
    private var lastSubtitle: String = "9乐器可视化演奏台"
    private var lastPlaying: Boolean = false

    private val mediaReceiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context?, intent: Intent?) {
            when (intent?.action) {
                ACTION_MEDIA_PREV -> dispatchJsMediaAction("prev")
                ACTION_MEDIA_TOGGLE -> dispatchJsMediaAction(if (lastPlaying) "pause" else "play")
                ACTION_MEDIA_NEXT -> dispatchJsMediaAction("next")
            }
        }
    }

    @JavascriptInterface
    fun isAvailable(): Boolean = true

    @JavascriptInterface
    fun setAutoRotate(enabled: Boolean, lockCurrent: Boolean) {
        activity.runOnUiThread {
            try {
                activity.requestedOrientation = when {
                    enabled -> ActivityInfo.SCREEN_ORIENTATION_FULL_SENSOR
                    lockCurrent -> ActivityInfo.SCREEN_ORIENTATION_LOCKED
                    else -> ActivityInfo.SCREEN_ORIENTATION_PORTRAIT
                }
            } catch (_: Throwable) {
            }
        }
    }

    @JavascriptInterface
    fun setKeepScreenOn(enabled: Boolean) {
        activity.runOnUiThread {
            try {
                if (enabled) {
                    activity.window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                } else {
                    activity.window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                }
            } catch (_: Throwable) {
            }
        }
    }

    @JavascriptInterface
    fun startKeepAlive(title: String, desc: String, percent: Int) {
        requestNotificationPermissionIfNeeded()
        setKeepScreenOn(true)
        try {
            val intent = Intent(activity, AeroStageKeepAliveService::class.java).apply {
                action = AeroStageKeepAliveService.ACTION_START
                putExtra(AeroStageKeepAliveService.EXTRA_TITLE, title)
                putExtra(AeroStageKeepAliveService.EXTRA_DESC, desc)
                putExtra(AeroStageKeepAliveService.EXTRA_PERCENT, percent.coerceIn(0, 100))
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                activity.startForegroundService(intent)
            } else {
                activity.startService(intent)
            }
        } catch (_: Throwable) {
        }
    }

    @JavascriptInterface
    fun updateKeepAlive(desc: String, percent: Int) {
        if (!AeroStageKeepAliveService.isRunning) return
        try {
            val intent = Intent(activity, AeroStageKeepAliveService::class.java).apply {
                action = AeroStageKeepAliveService.ACTION_UPDATE
                putExtra(AeroStageKeepAliveService.EXTRA_DESC, desc)
                putExtra(AeroStageKeepAliveService.EXTRA_PERCENT, percent.coerceIn(0, 100))
            }
            activity.startService(intent)
        } catch (_: Throwable) {
        }
    }

    @JavascriptInterface
    fun stopKeepAlive() {
        setKeepScreenOn(false)
        if (!AeroStageKeepAliveService.isRunning) return
        try {
            val intent = Intent(activity, AeroStageKeepAliveService::class.java).apply {
                action = AeroStageKeepAliveService.ACTION_STOP
            }
            activity.startService(intent)
        } catch (_: Throwable) {
        }
    }

    @JavascriptInterface
    fun isIgnoringBatteryOptimizations(): Boolean {
        return try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.M) {
                val pm = activity.getSystemService(Context.POWER_SERVICE) as PowerManager
                pm.isIgnoringBatteryOptimizations(activity.packageName)
            } else {
                true
            }
        } catch (_: Throwable) {
            false
        }
    }

    @SuppressLint("BatteryLife")
    @JavascriptInterface
    fun openBatteryOptimizationSettings(): Boolean {
        activity.runOnUiThread {
            try {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.M) {
                    val intent = Intent(Settings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS).apply {
                        data = Uri.parse("package:${activity.packageName}")
                    }
                    activity.startActivity(intent)
                }
            } catch (_: Throwable) {
                try {
                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.M) {
                        activity.startActivity(Intent(Settings.ACTION_IGNORE_BATTERY_OPTIMIZATION_SETTINGS))
                    }
                } catch (_: Throwable) {
                }
            }
        }
        return true
    }

    @JavascriptInterface
    fun updateMediaNotification(title: String, subtitle: String, isPlaying: Boolean) {
        lastTitle = title.ifBlank { "AeroStage 3D" }
        lastSubtitle = subtitle.ifBlank { "9乐器可视化演奏台" }
        lastPlaying = isPlaying
        activity.runOnUiThread {
            try {
                ensureMediaChannel()
                ensureMediaSession()
                ensureMediaReceiver()

                val session = mediaSession ?: return@runOnUiThread
                val meta = MediaMetadata.Builder()
                    .putString(MediaMetadata.METADATA_KEY_TITLE, lastTitle)
                    .putString(MediaMetadata.METADATA_KEY_ARTIST, lastSubtitle)
                    .build()
                session.setMetadata(meta)

                val actions = PlaybackState.ACTION_PLAY or
                    PlaybackState.ACTION_PAUSE or
                    PlaybackState.ACTION_PLAY_PAUSE or
                    PlaybackState.ACTION_SKIP_TO_PREVIOUS or
                    PlaybackState.ACTION_SKIP_TO_NEXT or
                    PlaybackState.ACTION_SEEK_TO
                val pbState = PlaybackState.Builder()
                    .setActions(actions)
                    .setState(
                        if (isPlaying) PlaybackState.STATE_PLAYING else PlaybackState.STATE_PAUSED,
                        PlaybackState.PLAYBACK_POSITION_UNKNOWN,
                        if (isPlaying) 1.0f else 0.0f
                    )
                    .build()
                session.setPlaybackState(pbState)
                session.isActive = true

                val piFlags = PendingIntent.FLAG_UPDATE_CURRENT or
                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.M) PendingIntent.FLAG_IMMUTABLE else 0

                val prevPi = PendingIntent.getBroadcast(
                    activity, 201, Intent(ACTION_MEDIA_PREV).setPackage(activity.packageName), piFlags
                )
                val togglePi = PendingIntent.getBroadcast(
                    activity, 202, Intent(ACTION_MEDIA_TOGGLE).setPackage(activity.packageName), piFlags
                )
                val nextPi = PendingIntent.getBroadcast(
                    activity, 203, Intent(ACTION_MEDIA_NEXT).setPackage(activity.packageName), piFlags
                )

                val launchIntent = activity.packageManager.getLaunchIntentForPackage(activity.packageName)?.apply {
                    flags = Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP
                }
                val contentPi = if (launchIntent != null) {
                    PendingIntent.getActivity(activity, 200, launchIntent, piFlags)
                } else {
                    null
                }

                val iconRes = activity.applicationInfo.icon.takeIf { it != 0 } ?: android.R.drawable.ic_media_play
                val toggleIcon = if (isPlaying) android.R.drawable.ic_media_pause else android.R.drawable.ic_media_play
                val toggleLabel = if (isPlaying) "暂停" else "播放"

                val builder = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                    Notification.Builder(activity, MEDIA_CHANNEL_ID)
                } else {
                    @Suppress("DEPRECATION")
                    Notification.Builder(activity)
                }
                @Suppress("DEPRECATION")
                val prevAction = Notification.Action.Builder(android.R.drawable.ic_media_previous, "上一曲", prevPi).build()
                @Suppress("DEPRECATION")
                val toggleAction = Notification.Action.Builder(toggleIcon, toggleLabel, togglePi).build()
                @Suppress("DEPRECATION")
                val nextAction = Notification.Action.Builder(android.R.drawable.ic_media_next, "下一曲", nextPi).build()
                builder
                    .setSmallIcon(iconRes)
                    .setContentTitle(lastTitle)
                    .setContentText(lastSubtitle)
                    .setOngoing(isPlaying)
                    .setOnlyAlertOnce(true)
                    .setVisibility(Notification.VISIBILITY_PUBLIC)
                    .addAction(prevAction)
                    .addAction(toggleAction)
                    .addAction(nextAction)
                    .setStyle(
                        Notification.MediaStyle()
                            .setMediaSession(session.sessionToken)
                            .setShowActionsInCompactView(0, 1, 2)
                    )
                if (contentPi != null) {
                    builder.setContentIntent(contentPi)
                }

                val nm = activity.getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
                nm.notify(MEDIA_NOTIF_ID, builder.build())
            } catch (_: Throwable) {
            }
        }
    }

    @JavascriptInterface
    fun clearMediaNotification() {
        activity.runOnUiThread {
            try {
                val nm = activity.getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
                nm.cancel(MEDIA_NOTIF_ID)
                mediaSession?.isActive = false
            } catch (_: Throwable) {
            }
        }
    }

    fun destroy() {
        stopKeepAlive()
        clearMediaNotification()
        try {
            if (mediaReceiverRegistered) {
                activity.unregisterReceiver(mediaReceiver)
                mediaReceiverRegistered = false
            }
        } catch (_: Throwable) {
        }
        try {
            mediaSession?.release()
            mediaSession = null
        } catch (_: Throwable) {
        }
    }

    private fun requestNotificationPermissionIfNeeded() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            if (activity.checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED) {
                activity.runOnUiThread {
                    try {
                        activity.requestPermissions(arrayOf(Manifest.permission.POST_NOTIFICATIONS), REQ_POST_NOTIF)
                    } catch (_: Throwable) {
                    }
                }
            }
        }
    }

    private fun ensureMediaChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val nm = activity.getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
            if (nm.getNotificationChannel(MEDIA_CHANNEL_ID) == null) {
                val ch = NotificationChannel(
                    MEDIA_CHANNEL_ID,
                    "AeroStage 3D 媒体播放控制",
                    NotificationManager.IMPORTANCE_LOW
                )
                ch.description = "在通知栏和锁屏界面直接控制播放、暂停与切歌"
                ch.setShowBadge(false)
                nm.createNotificationChannel(ch)
            }
        }
    }

    private fun ensureMediaSession() {
        if (mediaSession != null) return
        val session = MediaSession(activity, "AeroStageMediaSession")
        session.setCallback(object : MediaSession.Callback() {
            override fun onPlay() = dispatchJsMediaAction("play")
            override fun onPause() = dispatchJsMediaAction("pause")
            override fun onSkipToPrevious() = dispatchJsMediaAction("prev")
            override fun onSkipToNext() = dispatchJsMediaAction("next")
            override fun onSeekTo(pos: Long) = dispatchJsMediaAction("seek", pos / 1000.0)
        })
        mediaSession = session
    }

    private fun ensureMediaReceiver() {
        if (mediaReceiverRegistered) return
        val filter = IntentFilter().apply {
            addAction(ACTION_MEDIA_PREV)
            addAction(ACTION_MEDIA_TOGGLE)
            addAction(ACTION_MEDIA_NEXT)
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            activity.registerReceiver(mediaReceiver, filter, Context.RECEIVER_NOT_EXPORTED)
        } else {
            @Suppress("UnspecifiedRegisterReceiverFlag")
            activity.registerReceiver(mediaReceiver, filter)
        }
        mediaReceiverRegistered = true
    }

    private fun dispatchJsMediaAction(action: String, value: Double? = null) {
        val arg = if (value != null) "'$action', $value" else "'$action'"
        activity.runOnUiThread {
            try {
                webView.evaluateJavascript(
                    "window.__AEROSTAGE_MEDIA_ACTION__ && window.__AEROSTAGE_MEDIA_ACTION__($arg);",
                    null
                )
            } catch (_: Throwable) {
            }
        }
    }
}
"""

MAIN_ACTIVITY_KT_TEMPLATE = """package __PACKAGE__

import android.annotation.SuppressLint
import android.webkit.WebView

class MainActivity : TauriActivity() {
    private var nativeBridge: AeroStageNativeBridge? = null

    @SuppressLint("SetJavaScriptEnabled")
    override fun onWebViewCreate(webView: WebView) {
        super.onWebViewCreate(webView)
        try {
            val bridge = AeroStageNativeBridge(this, webView)
            nativeBridge = bridge
            webView.addJavascriptInterface(bridge, "AeroStageAndroid")
        } catch (_: Throwable) {
        }
    }

    override fun onDestroy() {
        nativeBridge?.destroy()
        nativeBridge = null
        super.onDestroy()
    }
}
"""


def _find_main_activity_and_package(android_main_dir: str) -> tuple[str, str, str]:
    java_root = os.path.join(android_main_dir, "java")
    if os.path.isdir(java_root):
        for root, _, files in os.walk(java_root):
            if "MainActivity.kt" in files:
                ma_path = os.path.join(root, "MainActivity.kt")
                with open(ma_path, "r", encoding="utf-8") as f:
                    src = f.read()
                m = re.search(r"^\s*package\s+([A-Za-z0-9_.]+)", src, re.M)
                pkg = m.group(1) if m else "com.aerostage.piano3d"
                return root, ma_path, pkg

    default_pkg = "com.aerostage.piano3d"
    default_dir = os.path.join(android_main_dir, "java", *default_pkg.split("."))
    os.makedirs(default_dir, exist_ok=True)
    return default_dir, os.path.join(default_dir, "MainActivity.kt"), default_pkg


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

    # 2. 确保网络、保活前台服务、WakeLock、通知与忽略电池优化权限完整
    for perm in REQUIRED_PERMISSIONS:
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

    # 5. 注册 AeroStageKeepAliveService（dataSync 前台服务）
    if "AeroStageKeepAliveService" not in xml:
        service_decl = (
            '        <service\n'
            '            android:name=".AeroStageKeepAliveService"\n'
            '            android:exported="false"\n'
            '            android:foregroundServiceType="dataSync" />\n'
            '    </application>'
        )
        xml = xml.replace("</application>", service_decl, 1)

    with open(manifest_path, "w", encoding="utf-8") as f:
        f.write(xml)
    print(f"[OK] 已更新 {manifest_path}（横竖屏 + 局域网 HTTP + 前台保活服务权限）")

    # 6. 写入零外部依赖 Kotlin 原生保活服务、MediaSession 播控与屏幕旋转桥接
    pkg_dir, main_activity_path, pkg_name = _find_main_activity_and_package(android_main_dir)
    service_kt_path = os.path.join(pkg_dir, "AeroStageKeepAliveService.kt")
    bridge_kt_path = os.path.join(pkg_dir, "AeroStageNativeBridge.kt")

    with open(service_kt_path, "w", encoding="utf-8") as f:
        f.write(KEEP_ALIVE_SERVICE_KT.replace("__PACKAGE__", pkg_name))
    with open(bridge_kt_path, "w", encoding="utf-8") as f:
        f.write(NATIVE_BRIDGE_KT.replace("__PACKAGE__", pkg_name))
    with open(main_activity_path, "w", encoding="utf-8") as f:
        f.write(MAIN_ACTIVITY_KT_TEMPLATE.replace("__PACKAGE__", pkg_name))

    print(f"[OK] 已生成原生 Android 桥接与保活服务 ({pkg_name}):")
    print(f"     - {service_kt_path}")
    print(f"     - {bridge_kt_path}")
    print(f"     - {main_activity_path}")


if __name__ == "__main__":
    target = (
        sys.argv[1]
        if len(sys.argv) > 1
        else os.path.join("src-tauri", "gen", "android", "app", "src", "main")
    )
    patch_android_main_dir(target)
