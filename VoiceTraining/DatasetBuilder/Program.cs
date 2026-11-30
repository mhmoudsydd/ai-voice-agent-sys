// Builds an Egyptian-Arabic speech dataset (LJSpeech layout: wavs/*.wav + metadata.csv "id|text")
// by synthesizing sentences with the local VoiceTut-TTS server. Used to train a small, fast CPU voice (Piper/VITS).
//
//   dotnet run -- corpus                 -> writes corpus.txt (~2000 sentences: sentences-base.txt + templates)
//   dotnet run -- synth [--limit 200]    -> synthesizes corpus.txt into dataset/ (resumable: skips finished lines)
//
// Options: --voice Rana  --device 1 (Vulkan GPU index)  --steps 12  --limit N
// VoiceTut is CC-BY-NC based: this dataset / voice is for personal, non-commercial use only.

using System.Diagnostics;
using System.IO;
using System.Net.Http;
using System.Net.Http.Json;
using System.Reflection;
using System.Text;
using System.Text.Json;

Console.OutputEncoding = Encoding.UTF8;

var root = FindTrainingFolder();
var corpusPath = Path.Combine(root, "corpus.txt");
var datasetDir = Path.Combine(root, "dataset");
string Option(string name, string fallback)
{
    var i = Array.IndexOf(args, "--" + name);
    return i >= 0 && i + 1 < args.Length ? args[i + 1] : fallback;
}

var command = args.FirstOrDefault() ?? "help";
switch (command)
{
    case "corpus":
        var lines = CorpusBuilder.Build(File.ReadAllLines(Path.Combine(root, "sentences-base.txt")));
        File.WriteAllLines(corpusPath, lines, new UTF8Encoding(false));
        Console.WriteLine($"corpus.txt: {lines.Count} sentences, {lines.Sum(l => l.Length)} characters");
        break;

    case "synth":
        await Synthesizer.RunAsync(
            corpusPath, datasetDir,
            voice: Option("voice", "Rana"),
            device: int.Parse(Option("device", "1")),
            steps: int.Parse(Option("steps", "12")),
            limit: int.Parse(Option("limit", "0")));
        break;

    default:
        Console.WriteLine("usage: corpus | synth [--limit N] [--voice Rana] [--device 1] [--steps 12]");
        break;
}

static string FindTrainingFolder()
{
    var dir = new DirectoryInfo(AppContext.BaseDirectory);
    while (dir != null && !File.Exists(Path.Combine(dir.FullName, "sentences-base.txt")))
        dir = dir.Parent;
    return dir?.FullName ?? throw new InvalidOperationException("VoiceTraining folder (sentences-base.txt) not found.");
}

/// <summary>Sentence corpus: hand-written base sentences + templated agent answers with varied numbers, places and products.</summary>
static class CorpusBuilder
{
    static readonly string[] Things = ["ماكينة", "منتج", "مورد", "موظف", "فرع", "عميل", "درج", "فاتورة", "طلبية", "مستودع", "عملية بيع", "رحلة تعبئة", "صنف", "مندوب", "سواق"];
    static readonly string[] Places = ["مستودع العاصمة الإدارية", "مدينة نصر", "الشيخ زايد", "المعادي", "التجمع الخامس", "إسكندرية", "المنصورة", "طنطا", "أسيوط", "الزقازيق", "بورسعيد", "السويس", "المهندسين", "الدقي", "شبرا", "حلوان", "مصر الجديدة", "أكتوبر", "العبور", "المعصرة", "الفرع الرئيسي", "المخزن الكبير", "الدور التاني", "المبنى الإداري"];
    static readonly string[] Products = ["بيبسي", "فانتا", "سبرايت", "كوكاكولا", "ريد بول", "ستينج", "كيت كات", "أوريو", "شيبسي", "تايجر", "جهينة", "عصير مانجا", "عصير برتقال", "ميه معدنية", "بسكوت", "شوكولاتة", "لبان", "مولتو", "بريك", "كرانشي", "سفن أب", "ميرندا", "دومتي", "نسكافيه"];
    static readonly string[] Names = ["محمد", "أحمد", "محمود", "مصطفى", "كريم", "عمر", "يوسف", "حسن", "سارة", "منى", "ياسمين", "نورا", "هبة", "مريم", "دينا", "رانيا", "إسلام", "شريف", "طارق", "عبد الرحمن"];
    static readonly string[] Days = ["السبت", "الحد", "الاتنين", "التلات", "الأربع", "الخميس", "الجمعة", "النهارده", "امبارح", "بكرة"];
    static readonly string[] Months = ["يناير", "فبراير", "مارس", "أبريل", "مايو", "يونيو", "يوليو", "أغسطس", "سبتمبر", "أكتوبر", "نوفمبر", "ديسمبر"];
    static readonly string[] MoneyThings = ["المبيعات", "المشتريات", "الفواتير", "المصاريف", "المرتبات", "الإيرادات", "المدفوعات", "التحصيلات"];

    public static List<string> Build(string[] baseLines)
    {
        var rng = new Random(20261113);
        T Pick<T>(T[] items) => items[rng.Next(items.Length)];
        int SmallNumber() => rng.Next(10) < 6 ? rng.Next(0, 13) : rng.Next(13, 100);
        int Money() => rng.Next(4) switch { 0 => rng.Next(1, 100), 1 => rng.Next(100, 1000), 2 => rng.Next(1000, 20000), _ => rng.Next(20000, 3_000_000) };
        string Price() => rng.Next(3) == 0 ? $"{rng.Next(1, 200)}.5" : rng.Next(1, 500).ToString();

        var templates = new Func<string>[]
        {
            () => $"عندك {SmallNumber()} {Pick(Things)} في {Pick(Places)}.",
            () => $"إجمالي {Pick(MoneyThings)} وصل {Money()} جنيه.",
            () => $"إجمالي {Pick(MoneyThings)} في {Pick(Places)} {Money()} جنيه.",
            () => $"سعر {Pick(Products)} {Price()} جنيه.",
            () => $"{Pick(Products)} بـ {Price()} جنيه، و{Pick(Products)} بـ {Price()} جنيه.",
            () => $"متوسط سعر {Pick(Products)} {Price()} جنيه.",
            () => $"مفيش ولا {Pick(Things)} في {Pick(Places)}.",
            () => $"في {Pick(Places)} {SmallNumber()} {Pick(Things)} بس.",
            () => $"أكتر {Pick(Things)} شغال هو اللي في {Pick(Places)}.",
            () => $"أغلى منتج عندك هو {Pick(Products)} وسعره {Price()} جنيه.",
            () => $"أرخص منتج عندك هو {Pick(Products)} بـ {Price()} جنيه.",
            () => $"اتباع {SmallNumber()} {Pick(Products)} {Pick(Days)}.",
            () => $"{Pick(Names)} استلم {SmallNumber()} طلبية {Pick(Days)}.",
            () => $"{Pick(Names)} و{Pick(Names)} شغالين في {Pick(Places)}.",
            () => $"الطلبية رقم {rng.Next(1, 5000)} وصلت يوم {Pick(Days)}.",
            () => $"الفاتورة رقم {rng.Next(100, 99999)} قيمتها {Money()} جنيه.",
            () => $"الماكينة رقم {rng.Next(1, 60)} فيها {rng.Next(5, 60)} درج.",
            () => $"الدرج رقم {rng.Next(1, 40)} فيه {SmallNumber()} {Pick(Products)}.",
            () => $"المخزون من {Pick(Products)} {rng.Next(0, 2000)} قطعة.",
            () => $"فاضل {SmallNumber()} {Pick(Products)} بس في الماكينة.",
            () => $"المبيعات في شهر {Pick(Months)} كانت {Money()} جنيه.",
            () => $"عندك {SmallNumber()} {Pick(Things)}، أساميهم {Pick(Names)} و{Pick(Names)} و{Pick(Names)}.",
            () => $"الساعة دلوقتي {rng.Next(1, 13)} و{rng.Next(1, 60)} دقيقة.",
            () => $"الاجتماع الساعة {rng.Next(1, 13)} يوم {Pick(Days)}.",
            () => $"الرحلة الجاية لـ {Pick(Places)} يوم {Pick(Days)}.",
            () => $"{Pick(Names)} اشترى {Pick(Products)} بـ {Price()} جنيه.",
            () => $"نسبة الزيادة {rng.Next(1, 100)} في المية.",
            () => $"الخصم على {Pick(Products)} {rng.Next(5, 60)} في المية.",
            () => $"عدد العملاء النهارده {rng.Next(0, 500)} عميل.",
            () => $"الحساب كله {Money()} جنيه و{rng.Next(1, 100)} قرش.",
        };

        var result = new List<string>();
        var seen = new HashSet<string>();
        foreach (var line in baseLines.Select(l => l.Trim()).Where(l => l.Length > 0 && !l.StartsWith('#')))
        {
            if (seen.Add(line)) result.Add(line);
        }

        // Each template is used evenly, ~2000 sentences in total
        int attempts = 0;
        while (result.Count < 2000 && attempts++ < 50_000)
        {
            var sentence = templates[attempts % templates.Length]();
            if (seen.Add(sentence)) result.Add(sentence);
        }

        return result;
    }
}

static class Synthesizer
{
    const int Port = 8089; // not the app's 8088, so the app can keep running

    public static async Task RunAsync(string corpusPath, string datasetDir, string voice, int device, int steps, int limit)
    {
        if (!File.Exists(corpusPath))
            throw new InvalidOperationException("Run 'corpus' first.");

        var toSpeech = typeof(Ai_Voice_Agent_Floating.Services.TextToSpeechService)
            .GetMethod("ConvertNumbersToPlainEgyptianWords", BindingFlags.NonPublic | BindingFlags.Static)!;

        var sentences = File.ReadAllLines(corpusPath).Where(l => l.Trim().Length > 0).ToList();
        if (limit > 0) sentences = sentences.Take(limit).ToList();

        var wavDir = Path.Combine(datasetDir, "wavs");
        Directory.CreateDirectory(wavDir);
        var metadataPath = Path.Combine(datasetDir, "metadata.csv");

        using var server = StartServer(device);
        using var http = new HttpClient { BaseAddress = new Uri($"http://127.0.0.1:{Port}"), Timeout = TimeSpan.FromMinutes(3) };
        await WaitForHealthAsync(http);

        var total = Stopwatch.StartNew();
        double audioSeconds = 0;
        int done = 0, skipped = 0, failed = 0;

        for (int i = 0; i < sentences.Count; i++)
        {
            var id = $"egy_{i + 1:D4}";
            var wavPath = Path.Combine(wavDir, id + ".wav");
            if (File.Exists(wavPath)) { skipped++; continue; }

            // Exactly the spoken form the app will send to the voice at runtime (numbers as Egyptian words)
            var spoken = ((string)toSpeech.Invoke(null, [sentences[i]])!).Replace('|', '،').Trim();

            try
            {
                var request = new { model = "voicetut", input = spoken, voice, language = "arz", num_inference_steps = steps };
                using var response = await http.PostAsJsonAsync("/v1/audio/speech", request);
                response.EnsureSuccessStatusCode();
                var bytes = await response.Content.ReadAsByteArrayAsync();
                if (bytes.Length < 2048) throw new InvalidOperationException("empty audio");

                await File.WriteAllBytesAsync(wavPath, bytes);
                await File.AppendAllTextAsync(metadataPath, $"{id}|{spoken}\n", new UTF8Encoding(false));
                audioSeconds += (bytes.Length - 44) / 48000.0; // 24 kHz, 16-bit mono
                done++;
            }
            catch (Exception ex)
            {
                failed++;
                Console.WriteLine($"[{id}] failed: {ex.Message}");
            }

            if ((done + failed) % 25 == 0)
            {
                var remaining = sentences.Count - i - 1;
                var perLine = total.Elapsed.TotalSeconds / Math.Max(1, done + failed);
                Console.WriteLine($"[{DateTime.Now:HH:mm}] {i + 1}/{sentences.Count}  audio {audioSeconds / 60:F1} min  ~{remaining * perLine / 60:F0} min left");
            }
        }

        Console.WriteLine($"DONE: {done} new, {skipped} already there, {failed} failed — {audioSeconds / 60:F1} min of new audio in {total.Elapsed.TotalMinutes:F0} min.");
    }

    static Process StartServer(int device)
    {
        var voiceTut = Path.GetFullPath(Path.Combine(FindAppFolder(), "VoiceTut"));
        var configPath = Path.Combine(Path.GetTempPath(), "voicetut_dataset_config.json");
        File.WriteAllText(configPath, JsonSerializer.Serialize(new
        {
            voice_dir = Path.Combine(voiceTut, "voices").Replace('\\', '/'),
            models = new[] { new { id = "voicetut", family = "omnivoice", path = Path.Combine(voiceTut, "models", "voicetut-tts-q8_0.gguf").Replace('\\', '/'), task = "tts" } }
        }));

        var psi = new ProcessStartInfo(Path.Combine(voiceTut, "bin", "audiocpp_server.exe"))
        {
            WorkingDirectory = Path.Combine(voiceTut, "bin"),
            UseShellExecute = false,
            CreateNoWindow = true
        };
        psi.Environment["GGML_VK_DISABLE_F16"] = "1";
        foreach (var a in new[] { "--config", configPath, "--no-ui", "--host", "127.0.0.1", "--port", Port.ToString(), "--backend", "vulkan", "--device", device.ToString(), "--threads", "4" })
            psi.ArgumentList.Add(a);

        var process = Process.Start(psi)!;
        AppDomain.CurrentDomain.ProcessExit += (_, _) => { try { process.Kill(true); } catch { } };
        Console.CancelKeyPress += (_, _) => { try { process.Kill(true); } catch { } };
        return process;
    }

    static string FindAppFolder()
    {
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir != null && !Directory.Exists(Path.Combine(dir.FullName, "VoiceTut")))
            dir = dir.Parent;
        return dir?.FullName ?? throw new InvalidOperationException("VoiceTut folder not found.");
    }

    static async Task WaitForHealthAsync(HttpClient http)
    {
        for (int i = 0; i < 120; i++)
        {
            try { if ((await http.GetAsync("/health")).IsSuccessStatusCode) return; } catch { }
            await Task.Delay(500);
        }
        throw new InvalidOperationException("VoiceTut server did not start.");
    }
}
