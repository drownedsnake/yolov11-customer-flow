"""Keyboard-accessible workbench menu, sharing the actual settings and offline manual."""
import tkinter as tk
from tkinter import messagebox, ttk

import app_help


class SettingsMenu(ttk.Menubutton):
    def __init__(self, parent, app):
        from local_app import FONT, INK, MUTED, PAPER, SOFT

        super().__init__(parent, text="设置与说明 ▾", style="Nav.TButton", width=0, takefocus=True)
        self.app = app
        root = app.root
        options = dict(tearoff=False, font=(FONT, -14), background=PAPER, foreground=INK,
                       activebackground=SOFT, activeforeground=INK, disabledforeground=MUTED,
                       borderwidth=1, activeborderwidth=0, relief="solid")
        menu = self.menu = tk.Menu(self, postcommand=self.refresh, **options)
        self.configure(menu=menu)
        for index, title in enumerate(("统计设置", "模型与机位")):
            menu.add_command(label=title, command=lambda i=index: self.settings(i))
        menu.add_separator()
        menu.add_command(label="使用说明", accelerator="F1", command=lambda: app_help.open_help(root))
        root.bind("<F1>", lambda event: app_help.open_help(root), add="+")
        guides = self.guides = tk.Menu(menu, **options)
        for topic in app_help.TOPICS:
            guides.add_command(label=topic, command=lambda name=topic: app_help.open_help(root, name))
        menu.add_cascade(label="操作指南", menu=guides)
        menu.add_separator()
        self.auto = tk.BooleanVar(self)
        self.download = tk.BooleanVar(self)
        updates = self.updates = tk.Menu(menu, postcommand=self.refresh_update, **options)
        updates.add_checkbutton(label="启动时自动检查更新", variable=self.auto, command=self.save_update)
        updates.add_checkbutton(label="自动下载并校验新版", variable=self.download, command=self.save_download)
        updates.add_command(label="立即检查更新", command=self.check)
        menu.add_cascade(label="软件更新", menu=updates)
        menu.add_command(label="版本与署名", command=self.about)

    def refresh(self):
        state = "disabled" if self.app.running else "normal"
        for index in (0, 1):
            self.menu.entryconfigure(index, state=state)

    def settings(self, index):
        if not self.app.running:
            self.app.show_options(index)

    def refresh_update(self):
        import app_update
        self.auto.set(app_update.auto_enabled())
        self.download.set(app_update.auto_download_enabled())
        self.updates.entryconfigure(1, state="disabled" if self.app.running or not self.auto.get() else "normal")
        self.updates.entryconfigure(0, state="disabled" if self.app.running else "normal")

    def save_download(self):
        import app_update
        if self.app.running or not self.auto.get():
            self.refresh_update()
            return
        try:
            app_update.set_auto_download(self.download.get())
        except (OSError, ValueError, RuntimeError) as exc:
            self.refresh_update()
            messagebox.showerror("无法保存下载设置", str(exc), parent=self.app.root)

    def save_update(self):
        import app_update
        if self.app.running:
            self.refresh_update()
            return
        try:
            app_update.set_auto_enabled(self.auto.get())
            self.refresh_update()
        except (OSError, ValueError, RuntimeError) as exc:
            self.refresh_update()
            messagebox.showerror("无法保存更新设置", str(exc), parent=self.app.root)

    def check(self):
        import app_update
        app_update.check_now(self.app.root)

    def about(self):
        from app_update import CURRENT
        from local_app import CREDIT
        messagebox.showinfo("版本与署名", f"Flow26  {CURRENT}\n本地客流工作台\n\n{CREDIT}", parent=self.app.root)
