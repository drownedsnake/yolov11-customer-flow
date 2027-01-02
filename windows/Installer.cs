// Build for .NET Framework 4.8 with the ZIP digest of this release substituted by CI.
// /test <new-directory> [/desktop] installs without GUI or launch. Links are opt-in here.
// /desktop <existing-directory> only creates or repairs a shortcut.
using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.IO.Compression;
using System.Net;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Runtime.InteropServices.ComTypes;
using System.Security.Cryptography;
using System.Text;
using System.Threading;
using System.Windows.Forms;

[assembly: AssemblyTitle("Flow26 本地客流分析与训练")]
[assembly: AssemblyProduct("Flow26")]
[assembly: AssemblyVersion("2.4.3.0")]
[assembly: AssemblyCopyright("copyright@drownedsnake")]

internal sealed class InstallEngine
{
    internal const string VersionName = "2.4.3";
#if RUNTIME_233
    // The small standalone update gets only the runtime from the previous signed-off
    // release. Its application, installer scripts and launcher are never extracted.
    private const string RuntimeVersion = "2.3.3";
#else
    private const string RuntimeVersion = VersionName;
#endif
    private const string Root = "https://github.com/drownedsnake/yolov11-customer-flow/releases/download/flow26-v" + RuntimeVersion + "/";
    private const string Archive = "Flow26-Windows-x64-v" + RuntimeVersion + ".zip";
    private const string Expected = "__ZIP_SHA256__";
    private const string BridgeHash = "__BRIDGE_SHA256__";
    private readonly string source = AppDomain.CurrentDomain.BaseDirectory;
    // Bind the char[] overloads available in Windows .NET Framework 4.x.
    // Some build hosts also expose TrimEnd(char) and Split(char, ...).
    private static readonly char[] Slash = new char[] { '/' };
    private static readonly char[] Tab = new char[] { '\t' };
    private static readonly char[] Separator = new char[] { Path.DirectorySeparatorChar };
    private readonly byte[] buffer = new byte[512 * 1024];
    private readonly Action<int, string> progress;
    private readonly Func<bool> cancelled;
    private int previous = -1;
    private long lastUpdate;

    public InstallEngine(Action<int, string> report, Func<bool> stop)
    {
        progress = report;
        cancelled = stop;
    }

    private void Update(int percent, string message, bool force = false)
    {
        if (cancelled()) throw new OperationCanceledException("已取消安装。");
        long now = DateTime.UtcNow.Ticks;
        if (force || percent != previous || now - lastUpdate > TimeSpan.TicksPerSecond)
        {
            lastUpdate = now;
            previous = percent;
            progress(percent, message);
        }
    }

    private static string Size(long n)
    {
        return (n / 1048576.0).ToString("N0") + " MB";
    }

    private void Transfer(Stream input, Stream output, long offset, long length, int begin, string status)
    {
        int read;
        while ((read = input.Read(buffer, 0, buffer.Length)) != 0)
        {
            output.Write(buffer, 0, read);
            offset += read;
            if (length > 0 && offset > length) throw new InvalidDataException("分卷大小不符。");
            Update(begin + (length > 0 ? (int)(25.0 * offset / length) : 0), status + "  ·  " + Size(offset));
        }
        if (length > 0 && offset != length) throw new EndOfStreamException("分卷传输中断。");
    }

    private void Part(FileStream output, string suffix, int index)
    {
        string name = Archive + suffix;
        int start = (index - 1) * 25;
        string local = Path.Combine(source, name);
        if (File.Exists(local))
        {
            using (FileStream file = File.OpenRead(local))
                Transfer(file, output, 0, file.Length, start, "正在读取本地分卷 " + index + " / 2");
            return;
        }
        long position = output.Position;
        string status = "正在下载分卷 " + index + " / 2";
        for (int attempt = 1; attempt <= 4; attempt++)
        {
            Update(start, status + (attempt > 1 ? "  ·  重试 " + (attempt - 1) : ""), true);
            long offset = output.Position - position;
            HttpWebRequest req = (HttpWebRequest)WebRequest.Create(Root + name);
            req.UserAgent = "Flow26-Setup/" + VersionName;
            req.Timeout = 30000;
            req.ReadWriteTimeout = 45000;
            if (offset > 0) req.AddRange(offset);
            try
            {
                using (HttpWebResponse response = (HttpWebResponse)req.GetResponse())
                {
                    if (response.ResponseUri.Scheme != Uri.UriSchemeHttps)
                        throw new InvalidDataException("下载地址必须使用 HTTPS。");
                    if (response.StatusCode == HttpStatusCode.OK)
                    {
                        // Some mirrors ignore Range. Restart this volume only.
                        output.SetLength(position);
                        output.Position = position;
                        offset = 0;
                    }
                    else if (response.StatusCode != HttpStatusCode.PartialContent ||
                             !(response.Headers["Content-Range"] ?? "").StartsWith("bytes " + offset + "-",
                                                                                  StringComparison.Ordinal))
                        throw new InvalidDataException("分卷续传响应无效。");
                    long total = response.ContentLength < 0 ? -1 : offset + response.ContentLength;
                    using (Stream input = response.GetResponseStream())
                        Transfer(input, output, offset, total, start, status);
                }
                return;
            }
            catch (Exception ex)
            {
                WebException web = ex as WebException;
                if (web != null && web.Response != null) web.Response.Close();
                if (attempt == 4 || (!(ex is IOException) && web == null)) throw;
                Thread.Sleep(attempt * 1000);
            }
        }
    }

    private void Verify(FileStream file)
    {
        Update(50, "正在核对完整包 SHA-256", true);
        using (SHA256 sha = SHA256.Create())
        {
            int count;
            while ((count = file.Read(buffer, 0, buffer.Length)) != 0)
            {
                sha.TransformBlock(buffer, 0, count, buffer, 0);
                Update(50 + (int)(7.0 * file.Position / file.Length), "正在核对完整包 SHA-256");
            }
            sha.TransformFinalBlock(new byte[0], 0, 0);
            string actual = BitConverter.ToString(sha.Hash).Replace("-", "");
            if (!String.Equals(Expected, actual, StringComparison.OrdinalIgnoreCase))
                throw new InvalidDataException("安装包校验失败。请检查安装器旁的 ZIP 或分卷是否为同一版本。");
            Update(57, "SHA-256 通过  ·  " + actual, true);
        }
        file.Position = 0;
    }

    private static string EntryPath(string name, string baseDir)
    {
        string path = name.Replace('\\', '/');
        if (!path.StartsWith("Flow26/", StringComparison.Ordinal))
            throw new InvalidDataException("压缩包根目录异常。");
        string relative = path.Substring(7).TrimEnd(Slash);
        if (relative.Length == 0) return null;
        foreach (string element in relative.Split(Slash))
        {
            if (element.Length == 0 || element == "." || element == ".." ||
                element.EndsWith(".") || element.EndsWith(" ") || element.IndexOf(':') >= 0 ||
                element.IndexOfAny(Path.GetInvalidFileNameChars()) >= 0)
                throw new InvalidDataException("压缩包内含无效路径。");
        }
        string full = Path.GetFullPath(Path.Combine(baseDir, relative));
        if (!full.StartsWith(baseDir + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("压缩包路径超出安装目录。");
        return full;
    }

    private static bool IsLink(string path)
    {
        return (File.GetAttributes(path) & FileAttributes.ReparsePoint) != 0;
    }

    // Read only known, unmodified runtime binaries. Never recurse through the old
    // installation, include its user projects, execute code from it, or hard-link.
    private void CopyRuntime(string old, string stage, Stream manifest, ZipArchive archive)
    {
        long total = 0, written = 0;
        var entries = new List<string[]>();
        var checkedDirs = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        using (var reader = new StreamReader(manifest, Encoding.UTF8))
        {
            string line;
            while ((line = reader.ReadLine()) != null)
            {
                string[] row = line.Split(Tab);
                if (row.Length != 3 || row[0].Length != 64) throw new InvalidDataException("运行库清单格式错误。");
                total = checked(total + Int64.Parse(row[1], System.Globalization.CultureInfo.InvariantCulture));
                entries.Add(row);
            }
        }
        if (total <= 0 || (archive == null && IsLink(old))) throw new InvalidDataException("无法复用本地环境。");
        string drive = Path.GetPathRoot(stage);
        if (drive.Length == 3 && drive[1] == ':' && new DriveInfo(drive).AvailableFreeSpace < total + 268435456L)
            throw new IOException("磁盘空间不足。请预留至少 " + Size(total + 268435456L) + "。");
        var files = new Dictionary<string, ZipArchiveEntry>(StringComparer.Ordinal);
        if (archive != null)
        {
            foreach (var entry in archive.Entries)
                if (entry.Name.Length > 0) files.Add(entry.FullName.Replace('\\', '/'), entry);
        }
        else checkedDirs.Add(old);
        using (SHA256 sha = SHA256.Create())
        {
            foreach (string[] row in entries)
            {
                string output = EntryPath(row[2], stage);
                string input = null;
                ZipArchiveEntry item = null;
                long size = Int64.Parse(row[1], System.Globalization.CultureInfo.InvariantCulture);
                if (archive == null)
                {
                    input = EntryPath(row[2], old);
                    string dir = Path.GetDirectoryName(input);
                    while (checkedDirs.Add(dir))
                    {
                        if (IsLink(dir)) throw new InvalidDataException("旧目录包含链接。");
                        dir = Path.GetDirectoryName(dir);
                    }
                    if (IsLink(input)) throw new InvalidDataException("旧文件为链接。");
                    if (new FileInfo(input).Length != size)
                        throw new InvalidDataException("运行库大小不符。");
                }
                else if (!files.TryGetValue(row[2], out item) || item.Length != size)
                    throw new InvalidDataException("基础包缺少运行库文件或大小不符：" + row[2]);
                Directory.CreateDirectory(Path.GetDirectoryName(output));
                using (Stream src = item == null ? (Stream)File.OpenRead(input) : item.Open())
                using (FileStream dst = new FileStream(output, FileMode.CreateNew, FileAccess.Write, FileShare.None))
                {
                    sha.Initialize();
                    int n;
                    while ((n = src.Read(buffer, 0, buffer.Length)) > 0)
                    {
                        sha.TransformBlock(buffer, 0, n, buffer, 0);
                        dst.Write(buffer, 0, n);
                        written += n;
                        if (archive == null)
                            Update(1 + (int)(56.0 * written / total), "正在校验并复制旧版运行环境，原安装保留");
                        else
                            Update(57 + (int)(34.0 * written / total), "正在校验并安装基础运行库");
                    }
                    sha.TransformFinalBlock(new byte[0], 0, 0);
                    if (dst.Length != size || !String.Equals(row[0], BitConverter.ToString(sha.Hash).Replace("-", ""),
                                       StringComparison.OrdinalIgnoreCase))
                        throw new InvalidDataException("运行库 SHA-256 不符。");
                }
            }
        }
    }

    // A verified in-app download can be four directories below the previous
    // installation on a custom drive. Never search arbitrary ancestor folders.
    internal static string UpdateOrigin()
    {
        DirectoryInfo folder = new DirectoryInfo(AppDomain.CurrentDomain.BaseDirectory);
        foreach (string part in new string[] { "flow26-v" + VersionName, "Updates", "Cache", "Flow26Data" })
        {
            if (folder == null || !String.Equals(folder.Name, part, StringComparison.OrdinalIgnoreCase))
                return null;
            folder = folder.Parent;
        }
        if (folder == null || folder.Parent == null || !File.Exists(Path.Combine(folder.FullName, "Flow26.exe")))
            return null;
        return folder.FullName;
    }

    private bool TryUpgrade(string parent, string stage)
    {
        string standard = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Flow26");
        string[] folders = {
            UpdateOrigin(),
            Path.Combine(parent, "v2.4.3-gpu-preview"), Path.Combine(standard, "v2.4.3-gpu-preview"),
            Path.Combine(parent, "v2.4.3-dedup-preview"), Path.Combine(standard, "v2.4.3-dedup-preview"),
            Path.Combine(parent, "v2.4.3-motion-preview"), Path.Combine(standard, "v2.4.3-motion-preview"),
            Path.Combine(parent, "v2.4.3-preview"), Path.Combine(standard, "v2.4.3-preview"),
            Path.Combine(parent, "v2.4.2"), Path.Combine(standard, "v2.4.2"), Path.Combine(source, "v2.4.2"),
            Path.Combine(parent, "v2.4.1"), Path.Combine(standard, "v2.4.1"), Path.Combine(source, "v2.4.1"),
            Path.Combine(parent, "v2.4.0"), Path.Combine(standard, "v2.4.0"), Path.Combine(source, "v2.4.0"),
            Path.Combine(parent, "v2.3.3"), Path.Combine(standard, "v2.3.3"), Path.Combine(source, "v2.3.3"),
            Path.Combine(parent, "v2.3.2"), Path.Combine(standard, "v2.3.2"), Path.Combine(source, "v2.3.2"),
            Path.Combine(parent, "v2.3.1"), Path.Combine(standard, "v2.3.1"), Path.Combine(source, "v2.3.1"),
            Path.Combine(parent, "v2.3.0"), Path.Combine(standard, "v2.3.0"), Path.Combine(source, "v2.3.0"),
            Path.Combine(parent, "v2.2.1"), Path.Combine(standard, "v2.2.1"), Path.Combine(source, "v2.2.1"),
            Path.Combine(parent, "v2.2.0"), Path.Combine(standard, "v2.2.0"), Path.Combine(source, "v2.2.0"),
            Path.Combine(parent, "v2.1.0"), Path.Combine(standard, "v2.1.0"), Path.Combine(source, "v2.1.0"),
            source
        };
        var visited = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (string folder in folders)
        {
            if (folder == null) continue;
            string old = Path.GetFullPath(folder).TrimEnd(Separator);
            if (!visited.Add(old) || !File.Exists(Path.Combine(old, "Flow26.exe"))) continue;
            try
            {
                ApplyBridge(old, stage, null);
                // This only identifies the source for diagnostics. CopyRuntime verifies
                // every byte against the same embedded manifest for all supported versions.
                string name = Path.GetFileName(old);
                bool fromPreview = name.StartsWith("v2.4.3-", StringComparison.OrdinalIgnoreCase);
                bool from242 = String.Equals(name, "v2.4.2", StringComparison.OrdinalIgnoreCase);
                bool from241 = String.Equals(name, "v2.4.1", StringComparison.OrdinalIgnoreCase);
                bool from240 = String.Equals(name, "v2.4.0", StringComparison.OrdinalIgnoreCase)
                    || (!String.Equals(name, "v2.3.3", StringComparison.OrdinalIgnoreCase)
                        && File.Exists(Path.Combine(old, "app_update.py")));
                bool from233 = String.Equals(name, "v2.3.3", StringComparison.OrdinalIgnoreCase)
                    || File.Exists(Path.Combine(old, "storage.py"));
                bool from232 = String.Equals(name, "v2.3.2", StringComparison.OrdinalIgnoreCase);
                bool from231 = String.Equals(name, "v2.3.1", StringComparison.OrdinalIgnoreCase);
                bool from230 = String.Equals(name, "v2.3.0", StringComparison.OrdinalIgnoreCase)
                    || File.Exists(Path.Combine(old, "quick_ui.py"));
                bool from221 = String.Equals(name, "v2.2.1", StringComparison.OrdinalIgnoreCase)
                    || File.Exists(Path.Combine(old, "save_report.py"));
                bool from220 = String.Equals(name, "v2.2.0", StringComparison.OrdinalIgnoreCase)
                    || (!String.Equals(name, "v2.1.0", StringComparison.OrdinalIgnoreCase)
                        && File.Exists(Path.Combine(old, "orientation.py")));
                Update(99, fromPreview ? "REUSED_PREVIEW  ·  已离线复用校验通过的预览版运行环境"
                                   : from242 ? "REUSED_V242  ·  已离线复用校验通过的 2.4.2 运行环境"
                                   : from241 ? "REUSED_V241  ·  已离线复用校验通过的 2.4.1 运行环境"
                                   : from240 ? "REUSED_V240  ·  已离线复用校验通过的 2.4.0 运行环境"
                                   : from233 ? "REUSED_V233  ·  已离线复用校验通过的 2.3.3 运行环境"
                                   : from232 ? "REUSED_V232  ·  已离线复用校验通过的 2.3.2 运行环境"
                                   : from231 ? "REUSED_V231  ·  已离线复用校验通过的 2.3.1 运行环境"
                                   : from230 ? "REUSED_V230  ·  已离线复用校验通过的 2.3.0 运行环境"
                                   : from221 ? "REUSED_V221  ·  已离线复用校验通过的 2.2.1 运行环境"
                                   : from220 ? "REUSED_V220  ·  已离线复用校验通过的 2.2.0 运行环境"
                                   : "REUSED_V210  ·  已离线复用校验通过的 2.1.0 运行环境", true);
                return true;
            }
            catch (IOException) { }
            catch (UnauthorizedAccessException) { }
            catch (InvalidDataException) { }
            Update(0, "旧环境未通过校验，将尝试其他来源", true);
            Directory.Delete(stage, true);
            Directory.CreateDirectory(stage);
        }
        return false;
    }

    private void ApplyBridge(string old, string stage, ZipArchive archive)
    {
        using (Stream payload = Assembly.GetExecutingAssembly().GetManifestResourceStream("Flow26.bridge"))
        {
            if (payload == null) throw new InvalidDataException("安装器缺少内置更新包。");
            using (SHA256 sha = SHA256.Create())
            {
                string hash = BitConverter.ToString(sha.ComputeHash(payload)).Replace("-", "");
                if (!String.Equals(hash, BridgeHash, StringComparison.OrdinalIgnoreCase))
                    throw new InvalidDataException("安装器内置文件损坏。");
            }
            payload.Position = 0;
            using (var zip = new ZipArchive(payload, ZipArchiveMode.Read, true, Encoding.UTF8))
            using (Stream manifest = zip.GetEntry("runtime.sha256").Open())
                CopyRuntime(old, stage, manifest, archive);
            payload.Position = 0;
            Extract(payload, stage, true, archive == null ? 58 : 92);
        }
    }

    private void Extract(Stream file, string stage, bool bridge = false, int start = 58)
    {
        using (ZipArchive zip = new ZipArchive(file, ZipArchiveMode.Read, true, Encoding.UTF8))
        {
            long total = 0, written = 0;
            foreach (ZipArchiveEntry entry in zip.Entries)
                total = checked(total + entry.Length);
            if (total <= 0) throw new InvalidDataException("压缩包为空。");
            string drive = Path.GetPathRoot(stage);
            if (drive.Length == 3 && drive[1] == ':' && new DriveInfo(drive).AvailableFreeSpace < total + 268435456L)
                throw new IOException("安装空间不足。请另选安装位置，至少需要 " + Size(total + 268435456L) + "。");
            Update(start, "正在安装应用、模型及训练环境", true);
            foreach (ZipArchiveEntry entry in zip.Entries)
            {
                if (bridge && entry.FullName == "runtime.sha256") continue;
                string path = EntryPath(entry.FullName, stage);
                if (path == null) continue;
                if (entry.Name.Length == 0)
                {
                    Directory.CreateDirectory(path);
                    continue;
                }
                Directory.CreateDirectory(Path.GetDirectoryName(path));
                using (Stream input = entry.Open())
                using (FileStream dest = new FileStream(path, FileMode.CreateNew, FileAccess.Write, FileShare.None))
                {
                    int n;
                    while ((n = input.Read(buffer, 0, buffer.Length)) > 0)
                    {
                        dest.Write(buffer, 0, n);
                        written += n;
                        Update(start + (int)((98.0-start) * written / total), "正在安装应用、模型及训练环境");
                    }
                    if (dest.Length != entry.Length) throw new InvalidDataException("文件解压不完整。");
                }
            }
        }
        Update(99, "正在检查程序和模型", true);
        string[] files = {
            "Flow26.exe", "windows/Flow26.ico", "local_app.py", "storage.py", "python/pythonw.exe", "python/python.exe",
            "count_gpu.py", "count_runtime/onnxruntime/capi/onnxruntime_providers_cuda.dll",
            "count_runtime/onnxruntime/capi/onnxruntime_pybind11_state.pyd",
            "models/orientation.onnx", "orientation.py", "app_help.py", "learning_ui.py",
            "models/yolo26s.onnx", "models/person-attributes-0238.onnx", "models/attributes-balanced.onnx",
            "app_menu.py", "app_update.py", "balanced_attributes.py", "licenses/PA100K.txt",
            "silhouette.py", "appearance_cues.py", "presets/appearance-cues.json", "models/parts.onnx",
            "models/outline.onnx", "presets/three-views.json",
            "retail_head.py", "presets/retail-head.json", "models/retail-vision.onnx",
            "licenses/Retail-NOTICE.txt", "licenses/OpenImages-credits.txt",
            "models/flow26n-person.onnx", "models/person-attributes.onnx", "models/yolo26n.pt",
            "python/Lib/site-packages/torch/lib/torch_cpu.dll", "gpu/torch/lib/torch_cuda.dll"
        };
        foreach (string name in files)
        {
            FileInfo item = new FileInfo(Path.Combine(stage, name));
            if (!item.Exists || item.Length <= 0) throw new InvalidDataException("缺少安装文件 " + name);
        }
    }

    public void Install(string destination)
    {
        if (!Environment.Is64BitOperatingSystem)
            throw new PlatformNotSupportedException("Flow26 需要 64 位 Windows。");
        if (Expected.Length != 64) throw new InvalidOperationException("安装包校验信息未配置。");
        destination = Path.GetFullPath(destination);
        if (Directory.Exists(destination) || File.Exists(destination))
            throw new IOException("目标位置已存在。请直接打开已安装的 Flow26，或另选位置。原文件未修改。");
        string parent = Path.GetDirectoryName(destination);
        Directory.CreateDirectory(parent);
        string work = Path.Combine(parent, ".f26-" + Guid.NewGuid().ToString("N").Substring(0, 14));
        if (Directory.Exists(work)) throw new IOException("无法创建独立安装目录。");
        Directory.CreateDirectory(work);
        try
        {
            string stage = Path.Combine(work, "app");
            string local = Path.Combine(source, Archive);
            Directory.CreateDirectory(stage);
            ServicePointManager.SecurityProtocol = SecurityProtocolType.Tls12;
            bool havePackage = File.Exists(local) ||
                (File.Exists(local + ".001") && File.Exists(local + ".002"));
            if (havePackage || !TryUpgrade(parent, stage))
            {
                if (!File.Exists(local))
                {
                    local = Path.Combine(work, Archive);
                    using (FileStream zip = new FileStream(local, FileMode.CreateNew, FileAccess.Write, FileShare.None))
                    {
                        Part(zip, ".001", 1);
                        Part(zip, ".002", 2);
                    }
                }
                using (FileStream zip = File.OpenRead(local))
                {
                    Verify(zip);
#if RUNTIME_233
                    using (var archive = new ZipArchive(zip, ZipArchiveMode.Read, true, Encoding.UTF8))
                        ApplyBridge(null, stage, archive);
#else
                    Extract(zip, stage);
#endif
                }
            }
            Update(99, "正在完成安装", true);
            Directory.Move(stage, destination);
        }
        finally
        {
            // Only remove files from our private staging folder. Never touch supplied archives.
            try { Directory.Delete(work, true); }
            catch (IOException) { }
            catch (UnauthorizedAccessException) { }
        }
    }
}

// Use Windows' Unicode Shell Link implementation directly. This works without
// Windows Script Host and preserves Chinese names on non-Chinese installations.
internal static class DesktopShortcut
{
    [ComImport, Guid("00021401-0000-0000-C000-000000000046")]
    private class ShellLink { }

    [ComImport, Guid("000214F9-0000-0000-C000-000000000046"),
     InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    private interface IShellLinkW
    {
        void GetPath([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder path, int size, IntPtr data, int flags);
        void GetIDList(out IntPtr id);
        void SetIDList(IntPtr id);
        void GetDescription([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder text, int size);
        void SetDescription([MarshalAs(UnmanagedType.LPWStr)] string text);
        void GetWorkingDirectory([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder path, int size);
        void SetWorkingDirectory([MarshalAs(UnmanagedType.LPWStr)] string path);
        void GetArguments([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder text, int size);
        void SetArguments([MarshalAs(UnmanagedType.LPWStr)] string text);
        void GetHotkey(out short key);
        void SetHotkey(short key);
        void GetShowCmd(out int cmd);
        void SetShowCmd(int cmd);
        void GetIconLocation([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder path, int size, out int index);
        void SetIconLocation([MarshalAs(UnmanagedType.LPWStr)] string path, int index);
        void SetRelativePath([MarshalAs(UnmanagedType.LPWStr)] string path, int reserved);
        void Resolve(IntPtr owner, int flags);
        void SetPath([MarshalAs(UnmanagedType.LPWStr)] string path);
    }

    [DllImport("shell32.dll", ExactSpelling = true, CharSet = CharSet.Unicode)]
    private static extern void SHChangeNotify(int code, uint flags, string file, IntPtr other);

    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern bool MoveFileEx(string source, string target, int flags);

    private static void Save(string file, string folder)
    {
        string exe = Path.Combine(folder, "Flow26.exe");
        IShellLinkW link = (IShellLinkW)new ShellLink();
        try
        {
            link.SetPath(exe);
            link.SetWorkingDirectory(folder);
            link.SetIconLocation(exe, 0);
            link.SetDescription("Flow26  ·  本地客流工作台");
            ((IPersistFile)link).Save(file, true);
        }
        finally { Marshal.FinalReleaseComObject(link); }
    }

    private static bool Same(string path, string other)
    {
        return String.Equals(Environment.ExpandEnvironmentVariables(path), other, StringComparison.OrdinalIgnoreCase);
    }

    // A null folder checks whether an existing, uncustomised link belongs to
    // Flow26. Never follow a link to find or run an old target.
    private static bool Matches(string file, string folder)
    {
        IShellLinkW link = (IShellLinkW)new ShellLink();
        try
        {
            ((IPersistFile)link).Load(file, 0);
            StringBuilder text = new StringBuilder(32768);
            link.GetArguments(text, text.Capacity);
            if (text.Length != 0) return false;
            link.GetPath(text, text.Capacity, IntPtr.Zero, 4);  // SLGP_RAWPATH
            string exe = Environment.ExpandEnvironmentVariables(text.ToString());
            if (!String.Equals(Path.GetFileName(exe), "Flow26.exe", StringComparison.OrdinalIgnoreCase)) return false;
            string parent = Path.GetDirectoryName(exe);
            if (folder != null && !Same(exe, Path.Combine(folder, "Flow26.exe"))) return false;
            link.GetWorkingDirectory(text, text.Capacity);
            if (!Same(text.ToString(), parent)) return false;
            int index;
            link.GetIconLocation(text, text.Capacity, out index);
            return index == 0 && Same(text.ToString(), exe);
        }
        catch (COMException) { return false; }
        catch (ArgumentException) { return false; }
        catch (IOException) { return false; }
        catch (UnauthorizedAccessException) { return false; }
        finally { Marshal.FinalReleaseComObject(link); }
    }

    internal static string Create(string path)
    {
        string folder = Path.GetFullPath(path);
        if (folder.Length > Path.GetPathRoot(folder).Length)
            folder = folder.TrimEnd(new char[] { Path.DirectorySeparatorChar });
        foreach (string part in new string[] { "Flow26.exe", "local_app.py", "windows/Flow26.ico", "python/pythonw.exe" })
        {
            if (!File.Exists(Path.Combine(folder, part)))
                throw new FileNotFoundException("请选择已安装的 Flow26 文件夹，缺少 " + part + "。");
        }
        // DesktopDirectory follows the current account's redirected folder
        // (including OneDrive). The logical Desktop is not a filesystem path.
        string desktop = Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory,
                                                   Environment.SpecialFolderOption.Create);
        if (String.IsNullOrEmpty(desktop) || !Directory.Exists(desktop))
            throw new DirectoryNotFoundException("无法访问当前账户的桌面。请检查桌面文件夹的位置和权限。");
        string temp = Path.Combine(desktop, "Flow26-" + Guid.NewGuid().ToString("N") + ".lnk");
        try
        {
            Save(temp, folder);
            if (!Matches(temp, folder)) throw new IOException("无法验证快捷方式中的启动路径。");
            for (int i = 1; i <= 100; i++)
            {
                string name = Path.Combine(desktop, i == 1 ? "Flow26.lnk" : "Flow26 (" + i + ").lnk");
                bool replace = File.Exists(name);
                if (Directory.Exists(name) || (replace && !Matches(name, null))) continue;
                // Publish only after the temporary file has been read back.
                // An unrelated item at the same name must survive the upgrade.
                if (!MoveFileEx(temp, name, replace ? 1 : 0))
                    throw new Win32Exception(Marshal.GetLastWin32Error());
                if (!Matches(name, folder)) throw new IOException("无法验证已保存的桌面快捷方式。\r\n" + name);
                SHChangeNotify(replace ? 0x2000 : 0x2, 0x5, name, IntPtr.Zero);  // UPDATEITEM / CREATE, PATHW
                return name;
            }
            throw new IOException("桌面上存在过多同名项目。请整理后重试。");
        }
        finally { if (File.Exists(temp)) File.Delete(temp); }
    }
}

internal sealed class Setup : Form
{
    private readonly BackgroundWorker worker = new BackgroundWorker();
    private readonly Label status = new Label();
    private readonly TextBox folder = new TextBox();
    private readonly Button browse = new Button();
    private readonly Button repair = new Button();
    private readonly Button primary = new Button();
    private readonly Button secondary = new Button();
    private readonly ProgressBar progress = new ProgressBar();
    private readonly CheckBox shortcut = new CheckBox();
    private readonly Color ink = Color.FromArgb(23, 25, 28);
    private readonly Color muted = Color.FromArgb(98, 105, 116);
    private string destination;
    private bool done;

    public Setup()
    {
        Text = "Flow26  ·  安装";
        Icon = System.Drawing.Icon.ExtractAssociatedIcon(Application.ExecutablePath);
        Font = new Font("Microsoft YaHei UI", 9.5f);
        BackColor = Color.White;
        ForeColor = ink;
        FormBorderStyle = FormBorderStyle.FixedDialog;
        MaximizeBox = false;
        StartPosition = FormStartPosition.CenterScreen;
        ClientSize = new Size(566, 362);
        Label title = new Label();
        title.Font = new Font(Font.FontFamily, 21, FontStyle.Bold);
        title.Text = "Flow26";
        title.ForeColor = ink;
        Add(title, 24, 18, 285, 49);
        Label version = new Label();
        version.Text = "v" + InstallEngine.VersionName + "     /     Windows  x64";
        version.ForeColor = muted;
        version.TextAlign = ContentAlignment.MiddleRight;
        Add(version, 293, 24, 247, 31);
        Label intro = new Label();
#if RUNTIME_233
        intro.Text = "优先复用本机环境，否则下载 2.3.3 基础包并校验运行库。\r\n程序和新模型均已内置。建议预留 15 GB，旧版与数据保留。";
#else
        intro.Text = "本地客流分析与训练    ·    包含 CPU 与 NVIDIA 训练环境\r\n建议预留 15 GB，旧版与数据保留。缺少运行库时联网下载。";
#endif
        Add(intro, 26, 73, 516, 53);
        Label caption = new Label();
        caption.Text = "安装位置    ·    训练数据及报表存放在此目录下的 Flow26Data";
        Add(caption, 26, 134, 502, 24);
        folder.ReadOnly = true;
        string origin = InstallEngine.UpdateOrigin();
        string parent = origin == null
            ? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Flow26")
            : Path.GetDirectoryName(origin);
        folder.Text = Path.Combine(parent, "v" + InstallEngine.VersionName);
        Add(folder, 28, 160, 420, 29);
        browse.Text = "更改位置";
        browse.FlatStyle = secondary.FlatStyle = FlatStyle.Flat;
        browse.FlatAppearance.BorderColor = secondary.FlatAppearance.BorderColor = Color.FromArgb(215, 218, 222);
        Add(browse, 456, 158, 82, 29);
        browse.Click += delegate {
            using (FolderBrowserDialog dialog = new FolderBrowserDialog())
            {
                dialog.Description = "选择保存 Flow26 的上级文件夹";
                if (dialog.ShowDialog(this) == DialogResult.OK)
                    folder.Text = Path.Combine(dialog.SelectedPath, "Flow26", "v" + InstallEngine.VersionName);
            }
        };
        shortcut.Checked = true;
        shortcut.Text = "创建桌面快捷方式";
        Add(shortcut, 28, 192, 300, 25);
        repair.Text = "补建桌面快捷方式";
        repair.FlatStyle = FlatStyle.Flat;
        repair.FlatAppearance.BorderColor = browse.FlatAppearance.BorderColor;
        Add(repair, 374, 190, 164, 30);
        repair.Click += delegate {
            using (FolderBrowserDialog dialog = new FolderBrowserDialog())
            {
                dialog.Description = "选择已安装的 Flow26.exe 所在文件夹。只创建快捷方式，不会重新安装。";
                dialog.ShowNewFolderButton = false;
                if (Directory.Exists(folder.Text)) dialog.SelectedPath = folder.Text;
                else if (origin != null) dialog.SelectedPath = origin;
                if (dialog.ShowDialog(this) == DialogResult.OK) CreateLink(dialog.SelectedPath, false);
            }
        };
        Add(progress, 28, 228, 509, 8);
        status.Text = "仅安装至当前用户，不修改系统 Python 或显卡驱动。";
        status.ForeColor = muted;
        Label credit = new Label();
        credit.Text = "copyright@drownedsnake";
        credit.ForeColor = muted;
        credit.TextAlign = ContentAlignment.MiddleLeft;
        Add(credit, 26, 298, 234, 40);
        status.AutoEllipsis = true;
        Add(status, 26, 244, 510, 40);
        primary.Text = "一键安装";
        primary.ForeColor = Color.White;
        primary.BackColor = ink;
        primary.FlatAppearance.BorderSize = 0;
        primary.FlatAppearance.MouseOverBackColor = Color.FromArgb(52, 56, 62);
        primary.FlatStyle = FlatStyle.Flat;
        Add(primary, 397, 298, 140, 40);
        secondary.Text = "退出";
        Add(secondary, 288, 298, 98, 40);
        primary.Click += Start;
        secondary.Click += delegate { Close(); };
        FormClosing += delegate(object sender, FormClosingEventArgs e) {
            if (worker.IsBusy)
            {
                e.Cancel = true;
                worker.CancelAsync();
                secondary.Enabled = false;
                status.Text = "正在安全停止，请稍候…";
            }
        };
        worker.WorkerReportsProgress = true;
        worker.WorkerSupportsCancellation = true;
        worker.DoWork += delegate {
            new InstallEngine((p, msg) => worker.ReportProgress(p, msg),
                              () => worker.CancellationPending).Install(destination);
        };
        worker.ProgressChanged += delegate(object sender, ProgressChangedEventArgs e) {
            progress.Value = e.ProgressPercentage;
            if (!worker.CancellationPending) status.Text = (string)e.UserState;
        };
        worker.RunWorkerCompleted += Finish;
        AcceptButton = primary;
    }

    private void Add(Control child, int x, int y, int width, int height)
    {
        child.SetBounds(x, y, width, height);
        Controls.Add(child);
    }

    private void Start(object sender, EventArgs e)
    {
        if (done)
        {
            try
            {
                Process.Start(new ProcessStartInfo(Path.Combine(destination, "Flow26.exe")) {
                    WorkingDirectory = destination, UseShellExecute = false
                });
                Close();
            }
            catch (Exception ex) { MessageBox.Show(this, ex.Message, "无法启动"); }
            return;
        }
        destination = folder.Text;
        browse.Enabled = primary.Enabled = shortcut.Enabled = repair.Enabled = false;
        secondary.Text = "取消";
        status.Text = "正在准备安装…";
        worker.RunWorkerAsync();
    }

    private void Finish(object sender, RunWorkerCompletedEventArgs e)
    {
        primary.Enabled = secondary.Enabled = repair.Enabled = true;
        secondary.Text = "退出";
        if (e.Error != null)
        {
            progress.Value = 0;
            browse.Enabled = shortcut.Enabled = true;
            status.Text = e.Error.Message;
            if (!(e.Error is OperationCanceledException))
                MessageBox.Show(this, e.Error.Message, "安装未完成", MessageBoxButtons.OK, MessageBoxIcon.Warning);
            return;
        }
        progress.Value = 100;
        done = true;
        primary.Text = "打开 Flow26";
        status.Text = "安装完成，可直接打开 Flow26。";
        if (shortcut.Checked) CreateLink(destination, true);
    }

    private void CreateLink(string path, bool installed)
    {
        string prefix = installed ? "安装完成。" : "";
        while (true)
        {
            try
            {
                string name = DesktopShortcut.Create(path);
                status.Text = prefix + "已创建并核对桌面快捷方式。\r\n" + name;
                return;
            }
            catch (Exception ex)
            {
                status.Text = prefix + "未创建桌面快捷方式，可随时点击“补建桌面快捷方式”。";
                string detail = prefix + "桌面快捷方式创建失败。\r\n" + ex.Message +
                    "\r\n\r\n程序位置：" + Path.Combine(path, "Flow26.exe");
                if (MessageBox.Show(this, detail, "未创建桌面快捷方式", MessageBoxButtons.RetryCancel,
                    MessageBoxIcon.Warning) != DialogResult.Retry) return;
            }
        }
    }
}

internal static class Program
{
    private static int Test(string target, bool desktop)
    {
        try
        {
            string path = Path.GetFullPath(target);
            Directory.CreateDirectory(Path.GetDirectoryName(path));
            string log = path + ".log";
            if (File.Exists(log)) log += "." + Guid.NewGuid().ToString("N");
            using (StreamWriter writer = new StreamWriter(new FileStream(log, FileMode.CreateNew, FileAccess.Write),
                                                           Encoding.UTF8))
            {
                writer.AutoFlush = true;
                try
                {
                    new InstallEngine((p, msg) => writer.WriteLine("{0}% {1}", p, msg), () => false).Install(path);
                    if (desktop) writer.WriteLine("DESKTOP_OK " + DesktopShortcut.Create(path));
                    writer.WriteLine("100% OK " + path);
                    return 0;
                }
                catch (Exception ex) { writer.WriteLine(ex.ToString()); return 1; }
            }
        }
        catch (Exception) { return 2; }
    }

    [STAThread]
    private static int Main(string[] args)
    {
        if (args.Length == 2 && args[0] == "/test") return Test(args[1], false);
        if (args.Length == 3 && args[0] == "/test" && args[2] == "/desktop") return Test(args[1], true);
        if (args.Length == 2 && args[0] == "/desktop")
        {
            try { DesktopShortcut.Create(args[1]); return 0; }
            catch (Exception) { return 1; }
        }
        if (args.Length != 0) return 2;
        Application.EnableVisualStyles();
        Application.SetCompatibleTextRenderingDefault(false);
        Application.Run(new Setup());
        return 0;
    }
}
