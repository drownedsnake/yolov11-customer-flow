"""Offline, searchable instructions. All content ships with the desktop app."""
import tkinter as tk
from tkinter import ttk

TOPICS = {
    "快速开始": [
        ("第一次统计", "点“选择文件夹”导入整批录像，或点“选择视频”挑几段。双击文件名可预览。只有勾选的录像才会参与统计，选中一行只改变预览。"),
        ("选择统计方式", "统计镜头里出现过多少人，用“画面人数”。只数穿过门口的人次，用“过线计数”，先核对线的位置和箭头。"),
        ("开始统计", "勾选至少一段可读取的录像。点“开始统计”，等队列结束后填写地点和日期，点“保存 Excel”。想先检查未判定记录，可暂不保存，回到工作台点“复核与修正”。"),
        ("不需要先训练", "程序自带行人检测、朝向和外观分类权重。先用一段熟悉的录像核对人数。漏人时检查检测框和区域，人数正确但分类不准时再调整男女模型。"),
        ("桌面快捷方式", "安装时勾选“创建桌面快捷方式”。桌面没有图标时，打开 2.4.2 安装包，点“补建桌面快捷方式”，选择包含 Flow26.exe 的安装文件夹即可，无须重新安装。若桌面已有其他同名文件，新图标会自动加编号。"),
        ("设置与说明", "这里可以展开统计设置、模型与机位、操作指南和软件更新。“软件更新”默认在启动时检查 GitHub 正式版，每 24 小时最多自动检查一次。可关闭检查或点“立即检查更新”。勾选“自动下载并校验新版”后，发现正式版会下载到 Flow26Data/Cache/Updates。校验通过后，打开文件夹，退出旧版再运行安装器。断网时可继续使用本地功能。"),
        ("查找按钮", "在上方输入按钮名称或关键词，例如“排除区”“未判定”“样本”。按 Esc 关闭说明。本说明离线可用。"),
    ],
    "人数与未判定": [
        ("画面人数", "同一段录像里，一条确认的行人轨迹只记一次。累计人数 = 男 + 女 + 未判定。例如男 34、女 51、未判定 15，合计 100 人。其中背面 20 人已经算在这 100 人里。不同录像分别计数，遮挡或重返画面可能造成重复。"),
        ("未判定", "已计入人数，但画面太小、遮挡、置信度不足、不同画面结论矛盾，或关闭了男女估计。不会按比例分到男女。点“复核与修正”，勾选“只看未判定”，选记录、更改分类、保存修改，再另存复核表。"),
        ("方向未定", "移动不足、轨迹太短或人工补录时，无法稳定确定方向。正向 + 反向 + 方向未定 = 累计人数。方向分组和顶部分类是对同一批人的不同描述，不能相加。"),
        ("其中背面", "“背面”描述身体朝向。背面行人和其他人一样，有足够外观证据就计入男或女，否则计入未判定。方向描述人往哪里走。"),
        ("过线计数", "按穿越次数计算。正向 + 反向 = 男 + 女 + 未判定。重复穿过可能记多次。背面方向仅用于过线报表的补充统计。"),
    ],
    "录像与队列": [
        ("选择视频 / 选择文件夹", "前者可多选，后者按文件名自然排序。勾选“含子目录”会一并查找下级目录。切换批次前，先保存上一批结果。"),
        ("全选 / 全不选 / 反选 / 仅失败", "前两项直接设置整批勾选状态，反选会交换勾选和未勾选。仅失败只勾选出错录像，重跑前先保存成功的结果。双击文件名预览，空格切换勾选。"),
        ("统计设置", "确认帧数越高，越能过滤瞬间误检，也可能漏掉短暂出现的人。帧间隔为 1 表示逐帧处理。多人密集、走得快时优先逐帧。并行进程为 0 时自动分配，内存紧张可设为 1。"),
        ("按钮为什么是灰色", "没有勾选录像时无法开始统计，未产生结果时不能复核或保存。任务进行中会锁定本批参数，停止并等任务结束后再修改。"),
    ],
    "区域与计数线": [
        ("有效区 / 排除区", "有效区只保留圈内的行人，排除区用于忽略橱窗、镜面等区域。画面人数按框中心判断，重叠时优先排除。排除区只用于画面人数。"),
        ("画框与调整", "选中要修改的区域，在空白处按住左键拖出矩形，或依次点至少 3 个角，程序自动闭合。按住 Shift 单击可在框内补点。拖圆点调整角，拖框内或边线移动整个区域。按 Esc 取消当前拖动。右键或“撤销”退回上一步。"),
        ("清除 / 全画面 / 右侧橱窗", "清除只重画当前对象。全画面清空有效区和排除区。右侧橱窗是示例，套用后请对照实际录像调整。"),
        ("计数线 / 换向", "进入过线计数，选“计数线”，依次点两个点画直线，继续点可画折线。拖端点调形状，拖线移动。箭头是正向，点“换向”可反转。计数线本身不代表行人身体朝向。"),
        ("单独设置 / 模型与机位", "默认整批共用区域，分辨率不同会自动缩放。只改某段时先双击文件名，再勾选“单独设置”。常用机位可保存为预设，下次加载后核对位置。"),
    ],
    "训练与标注": [
        ("一键训练", "在工作台勾选录像，点“一键训练”。先抽帧并预标注。核对每个人框和属性，正确才点“采纳并确认”。仅确认了框、没有男或女标签的样本可以训练行人检测，不能训练男女分类。"),
        ("视频训练", "从“导入样本”选择录像或合并往期项目。缺框时用鼠标左键拖框，误框可右键删除。点选框，按 1 标男、2 标女、3 设为未判定。Tab 切换选中框，Delete 删除选中框，Ctrl+Z 撤销。确认后才会写入项目。"),
        ("训练行人检测", "需要至少 4 张不同的已确认画面，且含行人。建议导入不同日期、角度和光线的录像，保留一些无人画面。训练后还要通过验证；至少需要 3 张不同的含人验证图，训练图不计入此数。"),
        ("继续训练", "一键训练会跳过已处理且内容没有变化的样本。自动续训优先使用当前启用且与项目匹配的快照。手动包含未确认样本得到的权重只保存为候选。"),
        ("训练设备", "优先试算 NVIDIA 显卡，试算不通过时使用 CPU。训练可能持续较久，可查看窗口中的进度或日志。停止会保留已保存的标注。"),
    ],
    "属性分类": [
        ("照片和录像怎么选", "已有按男、女分好的单人全身照，在“男女模型”分别添加照片或文件夹。录像请先打开视频标注，逐框选男或女并确认。不要把录像或照片当作 ONNX 导入。"),
        ("有效样本数", "同一项目内，已确认的视频框和已分类照片会合并去重。男女各至少 4 张有效样本才能开始。重复、过小、损坏、未确认或未标男女的样本不计入。两类出现同一张图时先修正矛盾标签。"),
        ("旧项目看不到数据", "先核对顶部的项目路径。在“合入往期项目”中选旧版 Flow26Data/Training 下含 samples 或 attribute_photos 的项目文件夹，例如 Default。只复制相关样本，旧数据不变。模型版本列表只显示已有模型，空表不表示没有样本。"),
        ("男女比例", "男女占比只统计有判断结果的人。例如男 15、女 18、未判定 9，男占 45.5%，女占 54.5%，判定覆盖率为 33 ÷ 42，即 78.6%。未判定已经计入总人数，程序不会把他们分给任何一类。Excel 的“男女比例”页还可按朝向看分组。"),
        ("正面、侧面、背面", "使用默认轮廓辅助时，同一条轨迹按可见角度获取人体外轮廓，转身可补充新角度。缺失角度不补造，遮挡严重时跳过。正面、侧面、背面和朝向未定按主要朝向归组，同一轨迹只计一次。朝向和行走方向分开统计。"),
        ("轮廓辅助", "默认自动选择最多三帧清晰画面，结合全身、头肩和零售场景分类器判断。只在画面人数模式中使用这套多帧分类。在“男女模型 → 模型版本”选择“轮廓辅助”可恢复默认。人形轮廓和头发长度只作辅助线索，短发、长发都不能单独决定分类。帽子、扎发、厚外套和遮挡都可能影响结果。内置模型无需先训练，项目样本数为 0 时也能用。"),
        ("样本不均衡", "训练时分批等量抽取两类，少的一类会重复使用。统计时逐人判断，没有男女配额，不会强制五五开。"),
        ("当前模型", "工作台上方的“训练版”指行人检测模型，外观模型请在“男女模型”中查看。自训版本启用后使用自己的分类模型。更换后需重新统计。"),
        ("内置 0230 / 0238", "这是两套已训练的行人外观模型。0230 较轻，0238 较大。可直接切换，在同一批样本上核对结果。训练只更新所选模型的分类层。外观估计不能确认个人性别。"),
        ("导入属性模型", "只用于恢复 Flow26 的 attributes.onnx，通常在项目的 attribute_runs/批次/ 下。best.onnx 是行人检测权重，应在“模型与机位”中打开。普通第三方 ONNX 不能直接作为本程序的分类层。"),
        ("增量训练与启用", "默认从当前启用的分类模型继续。只有在验证集独立、男女各有至少 3 张验证图、两类平均损失下降、没有一类退步且分类有改善时才自动切换。未通过的版本仍可查看。刚达到训练下限不一定满足自动切换条件。"),
    ],
    "学习中心": [
        ("当前模型与候选", "YOLO26n 是轻量行人检测模型，YOLO26s 是较大的备选模型。检测决定有没有人，男女分类由另一套模型处理。更换检测模型后重新统计才会产生新结果。"),
        ("对比模型", "选择一个已确认标注的训练批次，在相同的验证图上运行当前模型和候选模型。无需联网。没有批次时先做一次视频训练。对比过程中可以停止，原模型保持不变。"),
        ("怎么看结果", "漏检指真人框没匹配上，误检指多出来的检测框。召回率越高，漏人越少。F1 同时考虑误检和漏检。每帧人数平均绝对误差越小越好。这些数值不等同于整段视频的过线或去重准确率。"),
        ("切换与恢复", "检测对比要求 F1、召回率不降低且每帧人数误差不增大，至少一项改善。可查看历史批次及验证结论，按需恢复内置模型或上一版本。"),
    ],
    "复核与报表": [
        ("复核与修正", "选择录像和具体一行，用帧号定位。选择正确的分类后点“保存修改”。可筛选未判定记录。漏人用“按帧补录”，误计用剔除。修改只影响复核表，不会直接用于训练。"),
        ("保存报表 / 另存复核表", "填写地点、日期和保存位置。只有录像连续时才填首段开始时间，例如 08:30。时间会按实际片长累计。另存复核表请使用新文件名。暂不保存后仍能从工作台继续保存。"),
        ("合并旧表", "选择旧的客流明细文件，填写地点后另存汇总。历史修正列只适用于旧业务口径，已经修正过的不要再次勾选。"),
        ("数据目录 / 结果目录", "数据目录打开安装目录下的 Flow26Data。Training 存放按项目分类的样本、权重和日志，Reports 按月份保存报表，Settings 保存模型和机位设置。结果目录打开本次已保存报表的位置。"),
        ("GitHub 提问", "只有点提问才会打开浏览器。可以提供软件版本和报错文字。不要公开上传顾客照片、录像或能识别个人的信息。"),
    ],
}


def help_button(parent, topic="快速开始"):
    window = parent.winfo_toplevel()
    window.bind("<F1>", lambda event: open_help(window, topic))
    return ttk.Button(parent, text="使用说明", command=lambda: open_help(window, topic))


def open_help(parent, topic="快速开始"):
    existing = getattr(parent, "_flow_help", None)
    if existing and existing.winfo_exists():
        existing.lift()
        return existing
    from local_app import FONT, INK, MUTED, CREDIT
    win = parent._flow_help = tk.Toplevel(parent)
    win.title("Flow26   |   使用说明")
    win.transient(parent)
    win.geometry(f"{min(880, win.winfo_screenwidth()-50)}x{min(590, win.winfo_screenheight()-85)}")
    win.minsize(580, 370)
    previous = parent.grab_current()
    def close(event=None):
        win.destroy()
        if previous and previous.winfo_exists():
            previous.grab_set()
    win.protocol("WM_DELETE_WINDOW", close)
    win.bind("<Escape>", close)
    panel = ttk.Frame(win, padding=20)
    panel.pack(fill="both", expand=True)
    top = ttk.Frame(panel)
    top.pack(fill="x", pady=(0, 15))
    ttk.Label(top, text="使用说明", font=(FONT, -21, "bold")).pack(side="left", padx=(0, 22))
    ttk.Label(top, text="搜索按钮或问题", foreground=MUTED).pack(side="left")
    query = tk.StringVar(win)
    search = ttk.Entry(top, textvariable=query)
    search.pack(side="left", fill="x", expand=True, ipady=4, padx=8)
    ttk.Button(top, text="清空", width=6, command=lambda: query.set("")).pack(side="right")
    ttk.Label(panel, text=f"F1 打开说明      Esc 返回      ·      {CREDIT}", foreground=MUTED).pack(
        side="bottom", anchor="w", pady=(12, 0))
    menu = tk.Listbox(panel, width=16, font=(FONT, -15), borderwidth=0, highlightthickness=0,
                      activestyle="none", bg="#f4f5f6", fg=INK, selectbackground=INK, selectforeground="white",
                      exportselection=False)
    menu.pack(side="left", fill="y", padx=(0, 16))
    text = tk.Text(panel, font=(FONT, -15), wrap="char", bg="white", fg=INK, relief="flat",
                   spacing2=5, spacing3=8, highlightthickness=0, padx=6, width=1, height=1)
    sb = ttk.Scrollbar(panel, command=text.yview)
    sb.pack(side="right", fill="y")
    text.configure(yscrollcommand=sb.set)
    text.pack(fill="both", expand=True)
    text.tag_configure("title", font=(FONT, -20, "bold"), spacing3=10)
    text.tag_configure("name", font=(FONT, -16, "bold"), spacing1=9, spacing3=3)
    text.tag_configure("match", background="#ffe7a5")
    for key in TOPICS:
        menu.insert("end", key)
    menu.selection_set(list(TOPICS).index(topic) if topic in TOPICS else 0)

    def show(*_):
        q = query.get().strip().casefold()
        selected = menu.get(menu.curselection()[0]) if menu.curselection() else topic
        text.configure(state="normal")
        text.delete("1.0", "end")
        found = 0
        for name, sections in TOPICS.items():
            if not q and name != selected:
                continue
            items = [(a, b) for a, b in sections if not q or q in (name+a+b).casefold()]
            if items:
                text.insert("end", name+"\n", "title")
                for title, body in items:
                    text.insert("end", title+"\n", "name")
                    text.insert("end", body+"\n")
                    found += 1
        if not found:
            text.insert("end", "没有找到匹配内容。试试“视频”“未判定”或“训练”。")
        elif q:
            pos = "1.0"
            while (at := text.search(q, pos, "end", nocase=True)):
                pos = f"{at}+{len(q)}c"
                text.tag_add("match", at, pos)
        text.yview_moveto(0)
        text.configure(state="disabled")
    query.trace_add("write", show)
    menu.bind("<<ListboxSelect>>", lambda e: query.set(""))
    win.bind("<Control-f>", lambda e: search.focus_set())
    show()
    win.grab_set()
    search.focus_set()
    return win
