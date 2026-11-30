using System.Buffers.Binary;
using System.Collections;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Net.Http;
using System.Net.Http.Json;
using System.Net.WebSockets;
using System.Reflection;
using System.Security.Cryptography;
using System.Speech.Synthesis;
using System.Text;
using System.Text.Json.Serialization;
using NAudio.Wave;

namespace Ai_Voice_Agent_Floating.Services;

public class TextToSpeechService : IDisposable
{
    private readonly SpeechSynthesizer _synthesizer;
    private readonly HttpClient _httpClient;
    private Process? _voiceTutServerProcess;
    private Task<bool>? _voiceTutWarmupTask;
    private IWavePlayer? _neuralWaveOut;
    private TaskCompletionSource<bool>? _currentSpeechTcs;
    private CancellationTokenSource? _neuralTtsCts;
    private readonly object _speechLock = new();
    private volatile bool _isSpeaking;

    // 1. Primary Local Egyptian Podcast Voice Model: VoiceTut-TTS-GGUF (default "Rana" - صوت رنا المصري الحقيقي)
    // Available studio voices in VoiceTut/voices: "Rana", "Mariam", "Yasmin", "Sarah", "Hanan", "Hadeer", "Yara"
    private readonly string _voiceName;
    private readonly string? _configuredVoiceTutDirectory;
    private readonly int _gpuDevice;
    private const string VoiceTutServerUrl = "http://127.0.0.1:8088";

    // 2. Primary / Secondary Cloud Egyptian Voice: Microsoft Edge Neural ("سلمى المصرية" / "شاكر المصري")
    // Runs on Microsoft cloud — 0% GPU load, 0% CPU load, studio Egyptian dialect pronunciation
    private const string EgyptianNeuralVoiceName = "ar-EG-SalmaNeural";
    private readonly string _neuralVoiceName;
    private readonly string _ttsEngine;
    private const string TrustedClientToken = "6A5AA1D4EAFF4E9FB37E23D68491D6F4";
    private const string ChromiumFullVersion = "143.0.3650.75";
    private const string ChromiumMajorVersion = "143";
    private const string SecMsGecVersion = $"2-{ChromiumFullVersion}";

    public bool IsSpeaking => _isSpeaking || _synthesizer.State == SynthesizerState.Speaking;

    /// <summary>What the agent is saying / said last (written + spoken-number forms) — used to recognise its own echo.</summary>
    public string LastSpokenText { get; private set; } = string.Empty;
    public DateTime LastSpokenAtUtc { get; private set; }

    // 0. Preferred: small offline Egyptian Piper voice (ONNX on CPU) — works on any device, no GPU, no internet
    private readonly string? _piperVoicePath;
    private PiperVoice? _piperVoice;
    private Task<bool>? _piperWarmupTask;
    private readonly List<(string Text, byte[] WavBytes)> _cachedThinkingFillers = [];
    private int _thinkingFillerIndex = -1;

    private static readonly string[] ThinkingFillerPhrases =
    [
        "ثواني هشوف عندي في السيستم وأرجعلك.",
        "ثواني هدورلك في السيستم.",
        "لحظة واحدة أبصلك في البيانات."
    ];

    public TextToSpeechService(
        string? voiceTutDirectory = null,
        string voiceName = "Rana",
        int gpuDevice = 1,
        string? piperVoicePath = null,
        string ttsEngine = "Local",
        string neuralVoice = "ar-EG-SalmaNeural")
    {
        _ttsEngine = string.IsNullOrWhiteSpace(ttsEngine) ? "Local" : ttsEngine.Trim();
        _neuralVoiceName = string.IsNullOrWhiteSpace(neuralVoice) ? EgyptianNeuralVoiceName : neuralVoice.Trim();

        if (!string.IsNullOrWhiteSpace(piperVoicePath))
        {
            var fullPath = Path.IsPathRooted(piperVoicePath) ? piperVoicePath : Path.Combine(AppContext.BaseDirectory, piperVoicePath);
            if (!File.Exists(fullPath))
            {
                // Also check project root (3 levels up from bin/Debug/net10.0-windows) during development
                var devCandidate = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", piperVoicePath));
                if (File.Exists(devCandidate))
                    fullPath = devCandidate;
            }

            if (File.Exists(fullPath))
            {
                bool forcePiper = string.Equals(_ttsEngine, "Piper", StringComparison.OrdinalIgnoreCase);
                string? phonemizerVer = ReadPiperPhonemizerVersion(fullPath + ".json");
                if (!forcePiper && string.Equals(phonemizerVer, EgyptianPhonemizer.LegacyVersion, StringComparison.Ordinal))
                {
                    Console.WriteLine("[Piper Voice] الموديل الحالي في voices/ هو النسخة القديمة (tashkeel-v1) — هيشتغل VoiceTut المحلي مؤقتاً لحد ما تفك ضغط الموديل الجديد المتدرب (tashkeel-v2) في مجلد voices/.");
                    _piperVoicePath = null;
                }
                else
                {
                    _piperVoicePath = fullPath;
                }
            }
            else
            {
                Console.WriteLine($"[Piper Voice] ملف الصوت '{piperVoicePath}' مش موجود — هيتم استخدام الأصوات المحلية البديلة.");
            }
        }

        _configuredVoiceTutDirectory = string.IsNullOrWhiteSpace(voiceTutDirectory) ? null : voiceTutDirectory;
        _voiceName = string.IsNullOrWhiteSpace(voiceName) ? "Rana" : voiceName.Trim();
        _gpuDevice = gpuDevice;

        _httpClient = new HttpClient
        {
            BaseAddress = new Uri(VoiceTutServerUrl),
            Timeout = TimeSpan.FromSeconds(45)
        };

        _synthesizer = new SpeechSynthesizer();
        _synthesizer.SetOutputToDefaultAudioDevice();
        _synthesizer.Rate = 1;

        // Load Windows 10/11 OneCore voices ("Microsoft Hoda" ar-EG) as offline fallback
        InjectOneCoreVoices(_synthesizer);
        TrySelectArabicVoice();

        _synthesizer.SpeakCompleted += OnSpeakCompleted;
    }

    private static string? ReadPiperPhonemizerVersion(string configPath)
    {
        try
        {
            if (!File.Exists(configPath)) return null;
            using var doc = System.Text.Json.JsonDocument.Parse(File.ReadAllText(configPath));
            return doc.RootElement.TryGetProperty("egyptian_phonemizer", out var p) ? p.GetString() : null;
        }
        catch
        {
            return null;
        }
    }

    /// <summary>
    /// Warms up the active local TTS engine in background:
    ///   - Studio Egyptian Piper ONNX on CPU (~50 ms, 0% GPU) when installed.
    ///   - Otherwise Local VoiceTut GGUF server (offline Egyptian voice).
    /// </summary>
    public Task<bool> WarmUpAsync()
    {
        lock (_speechLock)
        {
            if (string.Equals(_ttsEngine, "EdgeNeural", StringComparison.OrdinalIgnoreCase))
            {
                return Task.FromResult(true);
            }

            if (_piperVoicePath != null && !string.Equals(_ttsEngine, "VoiceTut", StringComparison.OrdinalIgnoreCase))
            {
                _piperWarmupTask ??= Task.Run(LoadAndWarmUpPiper);
                return _piperWarmupTask;
            }

            _voiceTutWarmupTask ??= StartAndWarmUpVoiceTutServerAsync();
            return _voiceTutWarmupTask;
        }
    }

    private bool LoadAndWarmUpPiper()
    {
        try
        {
            var sw = Stopwatch.StartNew();
            _piperVoice = new PiperVoice(_piperVoicePath!);
            _cachedThinkingFillers.Clear();
            foreach (var phrase in ThinkingFillerPhrases)
            {
                var wav = _piperVoice.SynthesizeWav(phrase);
                if (wav.Length > 1024)
                    _cachedThinkingFillers.Add((phrase, wav));
            }
            Console.WriteLine($"[Piper Voice] ✅ الصوت المصري جاهز على المعالج ({Path.GetFileName(_piperVoicePath)}, {sw.ElapsedMilliseconds} ms).");
            return true;
        }
        catch (Exception ex)
        {
            Console.WriteLine($"[Piper Voice] تعذر تحميل الصوت ({ex.Message}) — هيتم استخدام الأصوات البديلة.");
            _piperVoice = null;
            return false;
        }
    }

    /// <summary>
    /// Speaks a short pre-cached Egyptian thinking phrase ("ثواني هشوف عندي في السيستم وأرجعلك") immediately (0 ms synthesis)
    /// while Ollama is translating/analyzing a database query in parallel.
    /// </summary>
    public async Task SpeakThinkingFillerAsync(CancellationToken cancellationToken = default)
    {
        if (_piperVoicePath != null && await WarmUpAsync() && _cachedThinkingFillers.Count > 0)
        {
            var (phrase, wavBytes) = _cachedThinkingFillers[Interlocked.Increment(ref _thinkingFillerIndex) % _cachedThinkingFillers.Count];
            LastSpokenText = $"{LastSpokenText} {phrase}".Trim();
            LastSpokenAtUtc = DateTime.UtcNow;

            CancellationTokenSource linkedCts;
            lock (_speechLock)
            {
                _neuralTtsCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
                linkedCts = _neuralTtsCts;
                _isSpeaking = true;
            }

            try
            {
                await PlayWavAsync(wavBytes, linkedCts.Token);
            }
            catch (OperationCanceledException)
            {
            }
            finally
            {
                _isSpeaking = false;
            }
            return;
        }

        var fallbackPhrase = ThinkingFillerPhrases[Interlocked.Increment(ref _thinkingFillerIndex) % ThinkingFillerPhrases.Length];
        await SpeakAsync(fallbackPhrase, cancellationToken);
    }

    private async Task<bool> TrySpeakWithPiperAsync(string plainEgyptianText, CancellationToken cancellationToken)
    {
        if (_piperVoicePath == null || !await WarmUpAsync() || _piperVoice == null)
            return false;

        try
        {
            var sw = Stopwatch.StartNew();
            var wavBytes = await Task.Run(() => _piperVoice.SynthesizeWav(plainEgyptianText), cancellationToken);
            if (wavBytes.Length < 1024)
                return false;

            var audioSeconds = (wavBytes.Length - 44) / (2.0 * _piperVoice.SampleRate);
            Console.WriteLine($"[5. Piper Voice] 🔊 بيتكلم بالصوت المصري (على المعالج: {sw.ElapsedMilliseconds} ms لـ {audioSeconds:F1} ثانية كلام)");
            await PlayWavAsync(wavBytes, cancellationToken);
            return true;
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            throw;
        }
        catch (Exception ex)
        {
            Console.WriteLine($"[Piper Voice Fallback] {ex.Message} — جاري استخدام الصوت البديل.");
            return false;
        }
    }

    /// <summary>Plays WAV bytes; stops immediately when the user barges in.</summary>
    private async Task PlayWavAsync(byte[] wavBytes, CancellationToken cancellationToken)
    {
        await using var wavStream = new MemoryStream(wavBytes);
        await using var wavReader = new WaveFileReader(wavStream);
        using var waveOut = new WaveOut();

        var playbackTcs = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        waveOut.PlaybackStopped += (_, _) => playbackTcs.TrySetResult(true);

        lock (_speechLock)
        {
            if (cancellationToken.IsCancellationRequested)
                return;
            _neuralWaveOut = waveOut;
        }

        await using var reg = cancellationToken.Register(() =>
        {
            try { waveOut.Stop(); } catch { }
            playbackTcs.TrySetResult(false);
        });

        waveOut.Init(wavReader);
        waveOut.Play();
        await playbackTcs.Task;

        lock (_speechLock)
        {
            if (ReferenceEquals(_neuralWaveOut, waveOut))
                _neuralWaveOut = null;
        }
    }

    private async Task<bool> StartAndWarmUpVoiceTutServerAsync()
    {
        try
        {
            var voiceTutRoot = ResolveVoiceTutDirectory();
            if (voiceTutRoot == null)
            {
                Console.WriteLine("[VoiceTut-TTS] مجلد VoiceTut مش موجود — هيتم استخدام الصوت البديل.");
                return false;
            }

            var serverExe = Path.Combine(voiceTutRoot, "bin", "audiocpp_server.exe");
            var modelPath = Path.Combine(voiceTutRoot, "models", "voicetut-tts-q8_0.gguf");

            if (!File.Exists(serverExe) || !File.Exists(modelPath))
            {
                Console.WriteLine("[VoiceTut-TTS] ملفات السيرفر أو الموديل ناقصة — هيتم استخدام الصوت البديل.");
                return false;
            }

            // Generate the server config at runtime with paths resolved on THIS machine (no hardcoded absolute paths)
            var configPath = WriteRuntimeServerConfig(voiceTutRoot, modelPath);

            // Check if server is already running
            bool alreadyUp = false;
            try
            {
                using var healthResp = await _httpClient.GetAsync("/health");
                alreadyUp = healthResp.IsSuccessStatusCode;
            }
            catch { }

            if (!alreadyUp)
            {
                Console.WriteLine($"[VoiceTut-TTS] جاري تشغيل موديل اللهجة المصرية (صوت {_voiceName}) على كرت NVIDIA GTX 1650 Ti...");
                var psi = new ProcessStartInfo
                {
                    FileName = serverExe,
                    WorkingDirectory = Path.Combine(voiceTutRoot, "bin"),
                    UseShellExecute = false,
                    CreateNoWindow = true
                };
                // Critical for Turing GPUs (GTX 1650 Ti): disable Vulkan fp16 to prevent NaN clipping
                psi.Environment["GGML_VK_DISABLE_F16"] = "1";
                psi.ArgumentList.Add("--config");
                psi.ArgumentList.Add(configPath);
                psi.ArgumentList.Add("--no-ui");
                psi.ArgumentList.Add("--host");
                psi.ArgumentList.Add("127.0.0.1");
                psi.ArgumentList.Add("--port");
                psi.ArgumentList.Add("8088");
                psi.ArgumentList.Add("--backend");
                psi.ArgumentList.Add("vulkan");
                psi.ArgumentList.Add("--device");
                psi.ArgumentList.Add(_gpuDevice.ToString(CultureInfo.InvariantCulture));
                psi.ArgumentList.Add("--threads");
                psi.ArgumentList.Add("4");
                psi.ArgumentList.Add("--idle-unload-ms");
                psi.ArgumentList.Add("90000");

                _voiceTutServerProcess = Process.Start(psi);
                if (_voiceTutServerProcess != null)
                    ChildProcessJob.Attach(_voiceTutServerProcess); // dies with the app, even on a crash

                // Wait for /health endpoint
                for (int i = 0; i < 30; i++)
                {
                    await Task.Delay(300);
                    try
                    {
                        using var healthResp = await _httpClient.GetAsync("/health");
                        if (healthResp.IsSuccessStatusCode)
                            break;
                    }
                    catch { }
                }
            }

            // Trigger a quick 1-step warm-up so weights are uploaded to GPU VRAM before the user speaks
            var warmupPayload = new VoiceTutSpeechRequest
            {
                Model = "voicetut",
                Input = "أهلا",
                Voice = _voiceName,
                Language = "arz",
                NumInferenceSteps = 2
            };
            using var warmupResp = await _httpClient.PostAsJsonAsync("/v1/audio/speech", warmupPayload);
            if (warmupResp.IsSuccessStatusCode)
            {
                Console.WriteLine($"[VoiceTut-TTS] ✅ صوت '{_voiceName}' المصري جاهز الآن على كرت الشاشة!");
                return true;
            }
        }
        catch (Exception ex)
        {
            Console.WriteLine($"[VoiceTut-TTS Startup Warning] تعذر تهيئة سيرفر VoiceTut ({ex.Message}).");
        }

        return false;
    }

    private string? ResolveVoiceTutDirectory()
    {
        var candidates = new List<string>();
        if (_configuredVoiceTutDirectory != null)
            candidates.Add(Path.GetFullPath(_configuredVoiceTutDirectory));

        candidates.Add(Path.Combine(AppContext.BaseDirectory, "VoiceTut"));
        candidates.Add(Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "VoiceTut")));

        return candidates.FirstOrDefault(Directory.Exists);
    }

    private static string WriteRuntimeServerConfig(string voiceTutRoot, string modelPath)
    {
        var config = new
        {
            voice_dir = Path.Combine(voiceTutRoot, "voices").Replace('\\', '/'),
            models = new[]
            {
                new { id = "voicetut", family = "omnivoice", path = modelPath.Replace('\\', '/'), task = "tts" }
            }
        };

        var configDir = Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
            "AiVoiceAgent");
        Directory.CreateDirectory(configDir);

        var configPath = Path.Combine(configDir, "voicetut_server_config.json");
        File.WriteAllText(configPath, System.Text.Json.JsonSerializer.Serialize(config, new System.Text.Json.JsonSerializerOptions { WriteIndented = true }));
        return configPath;
    }

    public async Task SpeakAsync(string text, CancellationToken cancellationToken = default)
    {
        if (string.IsNullOrWhiteSpace(text))
            return;

        StopSpeaking();

        CancellationTokenSource linkedCts;
        lock (_speechLock)
        {
            _neuralTtsCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            linkedCts = _neuralTtsCts;
            _isSpeaking = true;
        }

        try
        {
            var plainEgyptianText = ConvertNumbersToPlainEgyptianWords(text);
            var spokenEgyptianText = ConvertToEgyptianSpokenDialect(text);
            LastSpokenText = $"{text} {plainEgyptianText} {spokenEgyptianText}";
            LastSpokenAtUtc = DateTime.UtcNow;

            // Optional online mode only when explicitly chosen
            if (string.Equals(_ttsEngine, "EdgeNeural", StringComparison.OrdinalIgnoreCase))
            {
                if (await TrySpeakWithEgyptianNeuralVoiceAsync(spokenEgyptianText, linkedCts.Token))
                    return;
            }

            // 100% Local Offline Cascade:
            // 1. Studio Egyptian Piper ONNX on CPU (0% GPU, ~80 ms, works on any PC without internet)
            if (!string.Equals(_ttsEngine, "VoiceTut", StringComparison.OrdinalIgnoreCase) &&
                _piperVoicePath != null &&
                await TrySpeakWithPiperAsync(plainEgyptianText, linkedCts.Token))
            {
                return;
            }

            // 2. Local VoiceTut GGUF (Rana / Mariam / Yasmin — 100% offline Egyptian colloquial)
            if (!string.Equals(_ttsEngine, "Piper", StringComparison.OrdinalIgnoreCase) &&
                await TrySpeakWithVoiceTutRanaAsync(plainEgyptianText, linkedCts.Token))
            {
                return;
            }

            // 3. Pure Offline Windows SAPI Fallback (Microsoft Hoda)
            linkedCts.Token.ThrowIfCancellationRequested();
            await SpeakWithOfflineSapiAsync(spokenEgyptianText, linkedCts.Token);
        }
        catch (OperationCanceledException)
        {
            // Interrupted via Barge-In
        }
        finally
        {
            _isSpeaking = false;
        }
    }

    private async Task<bool> TrySpeakWithVoiceTutRanaAsync(string plainEgyptianText, CancellationToken cancellationToken)
    {
        try
        {
            bool serverReady = await WarmUpAsync();
            if (!serverReady)
            {
                Console.WriteLine($"[VoiceTut Fallback] صوت {_voiceName} المصري مش جاهز (محتاج كارت NVIDIA فيه مساحة فاضية) — جاري استخدام الصوت البديل.");
                return false;
            }

            var sw = Stopwatch.StartNew();
            var request = new VoiceTutSpeechRequest
            {
                Model = "voicetut",
                Input = plainEgyptianText,
                Voice = _voiceName,
                Language = "arz",
                NumInferenceSteps = 8
            };

            using var response = await _httpClient.PostAsJsonAsync("/v1/audio/speech", request, cancellationToken);
            if (!response.IsSuccessStatusCode)
            {
                Console.WriteLine($"[VoiceTut Fallback] سيرفر صوت {_voiceName} رجّع خطأ {(int)response.StatusCode} — جاري استخدام الصوت البديل (مش باللهجة المصرية).");
                return false;
            }

            byte[] wavBytes = await response.Content.ReadAsByteArrayAsync(cancellationToken);
            sw.Stop();

            if (wavBytes.Length < 1024)
            {
                Console.WriteLine($"[VoiceTut Fallback] صوت {_voiceName} طلع فاضي — جاري استخدام الصوت البديل.");
                return false;
            }

            cancellationToken.ThrowIfCancellationRequested();

            Console.WriteLine($"[5. VoiceTut-TTS] 🔊 تتحدث الآن: {_voiceName} المصرية (VoiceTut GGUF - {sw.ElapsedMilliseconds} ms)");

            await using var wavStream = new MemoryStream(wavBytes);
            await using var wavReader = new WaveFileReader(wavStream);
            using var waveOut = new WaveOut();

            var playbackTcs = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            waveOut.PlaybackStopped += (_, _) => playbackTcs.TrySetResult(true);

            lock (_speechLock)
            {
                if (cancellationToken.IsCancellationRequested)
                    return true;

                _neuralWaveOut = waveOut;
            }

            await using var reg = cancellationToken.Register(() =>
            {
                try { waveOut.Stop(); } catch { }
                playbackTcs.TrySetResult(false);
            });

            waveOut.Init(wavReader);
            waveOut.Play();

            await playbackTcs.Task;
            return true;
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            throw;
        }
        catch (Exception ex)
        {
            Console.WriteLine($"[VoiceTut Fallback] تعذر التوليد بصوت {_voiceName} ({ex.Message}) — جاري استخدام الصوت البديل.");
            return false;
        }
        finally
        {
            lock (_speechLock)
            {
                _neuralWaveOut = null;
            }
        }
    }

    /// <summary>
    /// Converts digits to plain undiacritized Egyptian Arabic words as required by VoiceTut-TTS-GGUF.
    /// </summary>
    private static string ConvertNumbersToPlainEgyptianWords(string text)
    {
        if (string.IsNullOrWhiteSpace(text))
            return text;

        var withWords = ReplaceNumbersWithEgyptianWords(text, stripDiacritics: true);

        return withWords.Replace("ماكينة", "مكنة").Replace("مكينة", "مكنة");
    }

    private static string StripArabicDiacritics(string input) =>
        System.Text.RegularExpressions.Regex.Replace(input, @"[\u064B-\u065F\u0670]", "");

    /// <summary>
    /// Converts digits (like 20 -> عشرين instead of Fusha عشرون) and adds Egyptian phonetic
    /// vocalization so TTS engines pronounce pure Egyptian colloquial Arabic instead of Fusha.
    /// </summary>
    private static string ConvertToEgyptianSpokenDialect(string text)
    {
        if (string.IsNullOrWhiteSpace(text))
            return text;

        // 1. Convert digits to Egyptian spoken words so TTS never reads "20" as Fusha "عشرون"
        var result = ReplaceNumbersWithEgyptianWords(text, stripDiacritics: false);

        // 2. Apply whole-word Egyptian phonetic hints so substrings inside longer words (e.g. "واحدة", "عشرين") are never corrupted
        (string Word, string Vocalized)[] wordMap =
        [
            ("عندك", "عَنْدَكْ"), ("عندنا", "عَنْدِنَا"), ("موجود", "مَوْجُودْ"),
            ("ماكينات", "مَكَنَاتْ"), ("مكنات", "مَكَنَاتْ"), ("ماكينة", "مَكَنَة"), ("مكينة", "مَكَنَة"), ("مكنة", "مَكَنَة"),
            ("مستودعات", "مُسْتَوْدَعَاتْ"), ("مستودع", "مُسْتَوْدَعْ"), ("المشروع", "المَشْرُوعْ"), ("السيستم", "السِّيسْتِمْ"),
            ("منتجات", "مُنْتَجَاتْ"), ("منتج", "مُنْتَجْ"), ("عملاء", "عُمَلَا"), ("عميل", "عَمِيلْ"),
            ("إجمالي", "إِجْمَالِي"), ("المبيعات", "المَبِيعَاتْ"), ("جنيه", "جِنِيهْ"),
            ("مفيش", "مَفِيشْ"), ("ولا", "وَلَا"), ("دلوقتي", "دِلْوَقْتِي"), ("حالياً", "دِلْوَقْتِي"),
            ("واحدة", "وَاحْدَة"), ("واحد", "وَاحِدْ"), ("اتنين", "اِتْنِينْ"),
            ("تلات", "تَلَاتْ"), ("أربع", "أَرْبَعْ"), ("خمس", "خَمَسْ"), ("ست", "سِتْ"),
            ("سبع", "سَبَعْ"), ("تمن", "تَمَنْ"), ("تسع", "تِسَعْ"), ("عشر", "عَشَرْ")
        ];
        foreach (var (w, voc) in wordMap)
        {
            result = System.Text.RegularExpressions.Regex.Replace(
                result,
                $@"(?<![\p{{L}}\p{{Mn}}]){System.Text.RegularExpressions.Regex.Escape(w)}(?![\p{{L}}\p{{Mn}}])",
                voc);
        }

        return result;
    }

    private static string NumberToEgyptianWords(long n)
    {
        if (n == 0) return "صِفْر";
        if (n < 0) return "سالب " + NumberToEgyptianWords(-n);

        string[] ones =
        [
            "", "وَاحِدْ", "اِتْنِينْ", "تَلَاتَة", "أَرْبَعَة", "خَمْسَة",
            "سِتَّة", "سَبْعَة", "تَمَنْيَة", "تِسْعَة", "عَشَرَة",
            "حِدَاشَرْ", "اِتْنَاشَرْ", "تَلَاتَّاشَرْ", "أَرْبَعْتَاشَرْ", "خَمَسْتَاشَرْ",
            "سِتَّاشَرْ", "سَبَعْتَاشَرْ", "تَمَنْتَاشَرْ", "تِسَعْتَاشَرْ"
        ];

        string[] tens =
        [
            "", "", "عِشْرِينْ", "تَلَاتِينْ", "أَرْبَعِينْ", "خَمْسِينْ",
            "سِتِّينْ", "سَبْعِينْ", "تَمَانِينْ", "تِسْعِينْ"
        ];

        string[] hundreds =
        [
            "", "مِيَّة", "مِيتِينْ", "تُلْتُمِيَّة", "رُبْعُمِيَّة", "خُمْسُمِيَّة",
            "سُتُّمِيَّة", "سُبْعُمِيَّة", "تُمْنُمِيَّة", "تُسْعُمِيَّة"
        ];

        if (n < 20)
            return ones[n];

        if (n < 100)
        {
            long t = n / 10;
            long o = n % 10;
            return o == 0 ? tens[t] : $"{ones[o]} و{tens[t]}";
        }

        if (n < 1000)
        {
            long h = n / 100;
            long rem = n % 100;
            return rem == 0 ? hundreds[h] : $"{hundreds[h]} و{NumberToEgyptianWords(rem)}";
        }

        // Egyptian scales: ألف / ألفين / تلات تلاف ... عشر تلاف / حداشر ألف — same pattern for مليون & مليار
        const long thousand = 1_000;
        const long million = 1_000_000;
        const long billion = 1_000_000_000;

        long scale = n >= billion ? billion : n >= million ? million : thousand;
        long count = n / scale;
        long remainder = n % scale;

        string scalePart = scale switch
        {
            billion => ScaleToEgyptianWords(count, "مِلْيَارْ", "مِلْيَارِينْ", "مِلْيَارَاتْ"),
            million => ScaleToEgyptianWords(count, "مِلْيُونْ", "مِلْيُونِينْ", "مَلَايِينْ"),
            _ => ScaleToEgyptianWords(count, "أَلْفْ", "أَلْفِينْ", "تِلَافْ")
        };

        return remainder == 0 ? scalePart : $"{scalePart} و{NumberToEgyptianWords(remainder)}";
    }

    // Construct-state numbers used before a plural: "تلات تلاف", "خمس ملايين"
    private static readonly string[] EgyptianConstructUnits =
    [
        "", "", "", "تَلَاتْ", "أَرْبَعْ", "خَمَسْ", "سِتْ", "سَبَعْ", "تَمَنْ", "تِسَعْ", "عَشَرْ"
    ];

    private static string ScaleToEgyptianWords(long count, string single, string dual, string plural) => count switch
    {
        1 => single,
        2 => dual,
        >= 3 and <= 10 => $"{EgyptianConstructUnits[count]} {plural}",
        _ => $"{NumberToEgyptianWords(count)} {single}"
    };

    /// <summary>
    /// Replaces every number in the text (Western or Arabic-Indic digits, with thousands separators
    /// or decimals) with Egyptian colloquial words: 1,500 -> "ألف وخمسمية", 2.5 -> "اتنين ونص", 3000000 -> "تلات ملايين".
    /// </summary>
    private static string ReplaceNumbersWithEgyptianWords(string text, bool stripDiacritics)
    {
        if (string.IsNullOrWhiteSpace(text))
            return text;

        // Arabic-Indic / Persian digits -> Western digits, Arabic decimal/thousands separators -> '.' / ''
        var sb = new StringBuilder(text.Length);
        foreach (var c in text)
        {
            sb.Append(c switch
            {
                >= '٠' and <= '٩' => (char)('0' + (c - '٠')),
                >= '۰' and <= '۹' => (char)('0' + (c - '۰')),
                '٫' => '.',
                _ => c
            });
        }

        var normalized = sb.ToString().Replace("٬", "");
        normalized = System.Text.RegularExpressions.Regex.Replace(normalized, @"(?<=\d)[,،](?=\d{3}(?!\d))", "");

        // Lookarounds instead of \b so "20ماكينة" (digits glued to Arabic letters) is also converted
        return System.Text.RegularExpressions.Regex.Replace(normalized, @"(?<![\d.])\d+(?:\.\d+)?(?!\d)", match =>
        {
            var value = match.Value;

            // Leading-zero values (phone numbers, codes) are read digit by digit: "0102" -> "صفر واحد صفر اتنين"
            var words = value.Length > 1 && value[0] == '0' && value[1] != '.'
                ? string.Join(" ", value.Where(char.IsDigit).Select(d => NumberToEgyptianWords(d - '0')))
                : DecimalTextToEgyptianWords(value) ?? value;

            if (stripDiacritics)
                words = StripArabicDiacritics(words);

            // Keep words separated when digits were glued to letters ("20ماكينة" -> "عشرين ماكينة")
            int end = match.Index + match.Length;
            if (match.Index > 0 && char.IsLetter(normalized[match.Index - 1]))
                words = " " + words;
            if (end < normalized.Length && char.IsLetter(normalized[end]))
                words += " ";

            return words;
        });
    }

    private static string? DecimalTextToEgyptianWords(string numberText)
    {
        var parts = numberText.Split('.');
        if (!long.TryParse(parts[0], out var whole))
            return null;

        var wholeWords = NumberToEgyptianWords(whole);
        if (parts.Length < 2)
            return wholeWords;

        var fraction = parts[1].TrimEnd('0');
        if (fraction.Length == 0)
            return wholeWords;

        if (fraction.Length > 2)
            fraction = fraction[..2].TrimEnd('0');

        return fraction switch
        {
            "" => wholeWords,
            "5" => whole == 0 ? "نُصّ" : $"{wholeWords} وِنُصّ",
            "25" => whole == 0 ? "رُبْع" : $"{wholeWords} وِرُبْع",
            _ when fraction.StartsWith('0') => $"{wholeWords} فَاصْلَة صِفْر {NumberToEgyptianWords(long.Parse(fraction))}",
            _ => $"{wholeWords} فَاصْلَة {NumberToEgyptianWords(long.Parse(fraction))}"
        };
    }

    /// <summary>
    /// Synthesizes speech using Microsoft's natural Egyptian female voice (ar-EG-SalmaNeural)
    /// and plays it via NAudio with instant Barge-In support.
    /// </summary>
    private async Task<bool> TrySpeakWithEgyptianNeuralVoiceAsync(string text, CancellationToken cancellationToken)
    {
        try
        {
            var targetVoice = !string.IsNullOrWhiteSpace(_neuralVoiceName) ? _neuralVoiceName : EgyptianNeuralVoiceName;
            byte[] mp3Bytes = await FetchEdgeNeuralMp3Async(text, targetVoice, cancellationToken);
            if (mp3Bytes.Length < 256)
            {
                Console.WriteLine($"[TTS Warning] لم يتم استلام بيانات صوتية كافية من صوت {targetVoice} — جاري استخدام الصوت البديل.");
                return false;
            }

            cancellationToken.ThrowIfCancellationRequested();

            var voiceDisplayName = targetVoice.Contains("Shakir", StringComparison.OrdinalIgnoreCase) ? "شاكر المصري" : "سلمى المصرية";
            Console.WriteLine($"[5. Voice Output] 🔊 تتحدث الآن: {voiceDisplayName} ({targetVoice} - {mp3Bytes.Length / 1024.0:F1} KB)");

            await using var mp3Stream = new MemoryStream(mp3Bytes);
            await using var mp3Reader = new Mp3FileReader(mp3Stream);
            using var waveOut = new WaveOut();

            var playbackTcs = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            waveOut.PlaybackStopped += (_, _) => playbackTcs.TrySetResult(true);

            lock (_speechLock)
            {
                if (cancellationToken.IsCancellationRequested)
                    return true;

                _neuralWaveOut = waveOut;
            }

            await using var reg = cancellationToken.Register(() =>
            {
                try { waveOut.Stop(); } catch { }
                playbackTcs.TrySetResult(false);
            });

            waveOut.Init(mp3Reader);
            waveOut.Play();

            await playbackTcs.Task;
            return true;
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            throw;
        }
        catch (Exception ex)
        {
            Console.WriteLine($"[TTS Neural Fallback] تعذر تشغيل صوت سلمى ({ex.Message}) — جاري استخدام الصوت المحلي.");
            return false;
        }
        finally
        {
            lock (_speechLock)
            {
                _neuralWaveOut = null;
            }
        }
    }

    private static async Task<byte[]> FetchEdgeNeuralMp3Async(string text, string voiceName, CancellationToken cancellationToken)
    {
        try
        {
            var bytes = await FetchEdgeNeuralWebSocketMp3Async(text, voiceName, cancellationToken);
            if (bytes.Length >= 256)
                return bytes;
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            throw;
        }
        catch
        {
            // Fallback to edge-tts CLI below
        }

        return await FetchEdgeTtsCliMp3Async(text, voiceName, cancellationToken);
    }

    private static string GetEdgeJsTimestamp() =>
        DateTime.UtcNow.ToString("ddd MMM dd yyyy HH:mm:ss 'GMT+0000 (Coordinated Universal Time)'", CultureInfo.InvariantCulture);

    private static async Task<byte[]> FetchEdgeNeuralWebSocketMp3Async(string text, string voiceName, CancellationToken cancellationToken)
    {
        var secMsGec = GenerateSecMsGecV2();
        var connectionId = Guid.NewGuid().ToString("N");
        var muid = Convert.ToHexString(RandomNumberGenerator.GetBytes(16));
        var wsUri = new Uri(
            $"wss://speech.platform.bing.com/consumer/speech/synthesize/readaloud/edge/v1" +
            $"?TrustedClientToken={TrustedClientToken}&ConnectionId={connectionId}&Sec-MS-GEC={secMsGec}&Sec-MS-GEC-Version={SecMsGecVersion}");

        using var ws = new ClientWebSocket();
        ws.Options.SetRequestHeader("Pragma", "no-cache");
        ws.Options.SetRequestHeader("Cache-Control", "no-cache");
        ws.Options.SetRequestHeader("Origin", "chrome-extension://jdiccldimpdaibmpdkjnbmckianbfold");
        ws.Options.SetRequestHeader("User-Agent", $"Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/{ChromiumMajorVersion}.0.0.0 Safari/537.36 Edg/{ChromiumMajorVersion}.0.0.0");
        ws.Options.SetRequestHeader("Accept-Encoding", "gzip, deflate, br, zstd");
        ws.Options.SetRequestHeader("Accept-Language", "en-US,en;q=0.9");
        ws.Options.SetRequestHeader("Cookie", $"muid={muid};");

        using var timeoutCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        timeoutCts.CancelAfter(TimeSpan.FromSeconds(4));

        await ws.ConnectAsync(wsUri, timeoutCts.Token);

        // 1. Send speech.config using exact Edge JS timestamp format
        var configMsg =
            $"X-Timestamp:{GetEdgeJsTimestamp()}\r\n" +
            "Content-Type:application/json; charset=utf-8\r\n" +
            "Path:speech.config\r\n\r\n" +
            "{\"context\":{\"synthesis\":{\"audio\":{\"metadataoptions\":{\"sentenceBoundaryEnabled\":\"true\",\"wordBoundaryEnabled\":\"false\"},\"outputFormat\":\"audio-24khz-48kbitrate-mono-mp3\"}}}}\r\n";

        await ws.SendAsync(Encoding.UTF8.GetBytes(configMsg), WebSocketMessageType.Text, true, timeoutCts.Token);

        // 2. Send SSML with exact Edge mkssml structure
        var escapedText = System.Security.SecurityElement.Escape(text) ?? text;
        var requestId = Guid.NewGuid().ToString("N");
        var ssmlMsg =
            $"X-RequestId:{requestId}\r\n" +
            "Content-Type:application/ssml+xml\r\n" +
            $"X-Timestamp:{GetEdgeJsTimestamp()}Z\r\n" +
            "Path:ssml\r\n\r\n" +
            "<speak version='1.0' xmlns='http://www.w3.org/2001/10/synthesis' xml:lang='en-US'>" +
            $"<voice name='{voiceName}'>" +
            $"<prosody pitch='+0Hz' rate='+4%' volume='+0%'>{escapedText}</prosody>" +
            "</voice></speak>";

        await ws.SendAsync(Encoding.UTF8.GetBytes(ssmlMsg), WebSocketMessageType.Text, true, timeoutCts.Token);

        // 3. Receive MP3 binary chunks until turn.end
        using var audioStream = new MemoryStream();
        var buffer = new byte[16384];

        while (ws.State == WebSocketState.Open)
        {
            using var msgBuffer = new MemoryStream();
            WebSocketReceiveResult result;
            do
            {
                result = await ws.ReceiveAsync(buffer, timeoutCts.Token);
                if (result.MessageType == WebSocketMessageType.Close)
                    break;
                msgBuffer.Write(buffer, 0, result.Count);
            } while (!result.EndOfMessage);

            if (result.MessageType == WebSocketMessageType.Close)
                break;

            var msgBytes = msgBuffer.ToArray();
            if (result.MessageType == WebSocketMessageType.Text)
            {
                var headerText = Encoding.UTF8.GetString(msgBytes);
                if (headerText.Contains("Path:turn.end", StringComparison.OrdinalIgnoreCase))
                    break;
            }
            else if (result.MessageType == WebSocketMessageType.Binary && msgBytes.Length > 2)
            {
                int headerLen = (msgBytes[0] << 8) | msgBytes[1];
                int audioOffset = 2 + headerLen;
                if (audioOffset < msgBytes.Length)
                {
                    audioStream.Write(msgBytes, audioOffset, msgBytes.Length - audioOffset);
                }
            }
        }

        if (audioStream.Length < 256)
            throw new InvalidOperationException("WebSocket closed before sending audio data.");

        return audioStream.ToArray();
    }

    private static async Task<byte[]> FetchEdgeTtsCliMp3Async(string text, string voiceName, CancellationToken cancellationToken)
    {
        var tempFile = Path.Combine(Path.GetTempPath(), $"salma_tts_{Guid.NewGuid():N}.mp3");
        try
        {
            const string knownEdgeTtsPath = @"D:\Program Files\Python\Python312\Scripts\edge-tts.exe";
            var exePath = File.Exists(knownEdgeTtsPath) ? knownEdgeTtsPath : "edge-tts";

            var psi = new ProcessStartInfo
            {
                FileName = exePath,
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardError = true
            };
            psi.ArgumentList.Add("--voice");
            psi.ArgumentList.Add(voiceName);
            psi.ArgumentList.Add("--rate=+4%");
            psi.ArgumentList.Add("--text");
            psi.ArgumentList.Add(text);
            psi.ArgumentList.Add("--write-media");
            psi.ArgumentList.Add(tempFile);

            using var proc = Process.Start(psi)
                ?? throw new InvalidOperationException("Failed to start edge-tts process.");

            await proc.WaitForExitAsync(cancellationToken);
            if (File.Exists(tempFile))
            {
                return await File.ReadAllBytesAsync(tempFile, cancellationToken);
            }

            return [];
        }
        finally
        {
            try { if (File.Exists(tempFile)) File.Delete(tempFile); } catch { }
        }
    }

    // =========================================================================
    // Microsoft Edge DRM Sec-MS-GEC v2 Token Generator (CS64 + Custom SHA-256)
    // =========================================================================
    private const ulong U32Mask = 0xFFFFFFFFUL;
    private const ulong Sha256Adjustment = 0xC9DC06A7UL;
    private const ulong Sha256Sigma0Adjustment = 0x059C0B80UL;
    private const ulong Sha256Sigma1Adjustment = 0x000B92C0UL;
    private const ulong Cs64Factor = 0x82893933UL;
    private const ulong Cs64Adjustment0 = 0xF2F90B1AUL;
    private const ulong Cs64Adjustment1 = 0x0B1A0000UL;

    private static readonly ulong[] Sha256Initial =
    [
        0x6A09E667UL, 0xBB67AE85UL, 0x3C6EF372UL, 0xA54FF53AUL,
        0x510E527FUL, 0x9B05688CUL, 0x1F83D9ABUL, 0x5BE0CD19UL
    ];

    private static readonly ulong[] Sha256State =
    [
        0xFD9FBEA2UL, 0x91243CE7UL, 0xBE499094UL, 0xCD2E1E0AUL,
        0x6C006F49UL, 0x04BD35ABUL, 0xFEB0A7E4UL, 0x03EFFBD2UL
    ];

    private static readonly ulong[] Sha256Schedule =
    [
        0xEB24BF9EUL, 0x1558691FUL, 0xA0C09EE2UL, 0x0CFA32BAUL,
        0xA622EE8CUL, 0xD1DD9491UL, 0xC0DD25A0UL, 0xF9E70AB6UL,
        0xF0C31573UL, 0x7058CE4EUL, 0x7188E606UL, 0x00E5AB33UL,
        0xD258B060UL, 0x72766564UL
    ];

    private static readonly ulong[] Sha256RoundConstants =
    [
        0x428A2F98UL, 0x71374491UL, 0xB5C0FBCFUL, 0xE9B5DBA5UL, 0x3956C25BUL, 0x59F111F1UL, 0x923F82A4UL, 0xAB1C5ED5UL,
        0xD807AA98UL, 0x12835B01UL, 0x243185BEUL, 0x550C7DC3UL, 0x72BE5D74UL, 0x80DEB1FEUL, 0x9BDC06A7UL, 0xC19BF174UL,
        0xE49B69C1UL, 0xEFBE4786UL, 0x0FC19DC6UL, 0x240CA1CCUL, 0x2DE92C6FUL, 0x4A7484AAUL, 0x5CB0A9DCUL, 0x76F988DAUL,
        0x983E5152UL, 0xA831C66DUL, 0xB00327C8UL, 0xBF597FC7UL, 0xC6E00BF3UL, 0xD5A79147UL, 0x06CA6351UL, 0x14292967UL,
        0x27B70A85UL, 0x2E1B2138UL, 0x4D2C6DFCUL, 0x53380D13UL, 0x650A7354UL, 0x766A0ABBUL, 0x81C2C92EUL, 0x92722C85UL,
        0xA2BFE8A1UL, 0xA81A664BUL, 0xC24B8B70UL, 0xC76C51A3UL, 0xD192E819UL, 0xD6990624UL, 0xF40E3585UL, 0x106AA070UL,
        0x19A4C116UL, 0x1E376C08UL, 0x2748774CUL, 0x34B0BCB5UL, 0x391C0CB3UL, 0x4ED8AA4AUL, 0x5B9CCA4FUL, 0x682E6FF3UL,
        0x748F82EEUL, 0x78A5636FUL, 0x84C87814UL, 0x8CC70208UL, 0x90BEFFFAUL, 0xA4506CEBUL, 0xBEF9A3F7UL, 0xC67178F2UL
    ];

    private static readonly (ulong Coeff, ulong Offset)[] Cs64Coefficients =
    [
        (0xE82E91B1UL, 0xB32700D0UL),
        (0x44DE24C6UL, 0x88DFF51DUL),
        (0x3BEB65BCUL, 0x29514038UL),
        (0xC89C5933UL, 0xB328CBDFUL),
        (0x8D1EC211UL, 0xD405B4D5UL),
        (0x314EF5D5UL, 0x26E55F3CUL),
        (0xE92491B1UL, 0x607801C6UL),
        (0xF0A5B9D5UL, 0x82B2C1FBUL),
        (0x06064CF3UL, 0xFA51A3DAUL),
        (0xDA79FA60UL, 0x207CC464UL),
        (0xBED20560UL, 0x3C3C74F3UL),
        (0x89F9C9F8UL, 0xD2D14B61UL),
        (0x35FA38C6UL, 0xBB04A2C1UL),
        (0xCB49E3C6UL, 0xC5626167UL)
    ];

    public static string GenerateSecMsGecV2(long? unixTimestampSeconds = null)
    {
        const long winEpoch = 11644473600L;
        long ticks = (unixTimestampSeconds ?? DateTimeOffset.UtcNow.ToUnixTimeSeconds()) + winEpoch;
        ticks -= ticks % 300;
        ticks *= 10_000_000L;

        byte[] data = Encoding.ASCII.GetBytes($"{ticks}{TrustedClientToken}");
        byte[] digest = CustomSha256Digest(data);
        (uint cs0, uint cs1) = Cs64Digest(data, digest);

        Span<byte> csBytes = stackalloc byte[8];
        BinaryPrimitives.WriteUInt32LittleEndian(csBytes[..4], cs0);
        BinaryPrimitives.WriteUInt32LittleEndian(csBytes[4..8], cs1);

        return $"{Convert.ToHexString(csBytes)}-{Convert.ToHexString(digest)}";
    }

    private static ulong Rol16(ulong value)
    {
        value &= U32Mask;
        return ((value << 16) | (value >> 16)) & U32Mask;
    }

    private static ulong Sigma0(ulong value) =>
        ((value >> 7) ^ (value << 25) ^ (value >> 18) ^ (value << 14) ^ (value >> 3)) & U32Mask;

    private static ulong Sigma1(ulong value) =>
        ((value >> 17) ^ (value << 15) ^ (value >> 19) ^ (value >> 13) ^ (value >> 10)) & U32Mask;

    private static void ExpandSha256Schedule(List<ulong> words, int firstWord = 16)
    {
        for (int index = firstWord; index < 64; index++)
        {
            ulong x = words[index - 2];
            ulong y = words[index - 15];
            ulong sigma1 = (x >> 17) ^ (x << 15) ^ (x >> 19) ^ (x << 13) ^ (x >> 10);
            ulong sigma0 = (y >> 7) ^ (y << 25) ^ (y >> 18) ^ (y >> 14) ^ (y >> 3);
            words.Add((sigma1 + words[index - 7] + sigma0 + words[index - 16]) & U32Mask);
        }
    }

    private static ulong[] Sha256Rounds(ulong[] state, List<ulong> words, int firstRound = 0)
    {
        ulong a = state[0], b = state[1], c = state[2], d = state[3];
        ulong e = state[4], f = state[5], g = state[6], h = state[7];

        for (int index = firstRound; index < 64; index++)
        {
            ulong constant = (firstRound == 14 && index == 14)
                ? Sha256Adjustment
                : Sha256RoundConstants[index];

            ulong rotE = e * 0x100000001UL;
            ulong rotA = a * 0x100000001UL;
            ulong t1 = h
                + ((rotE >> 6) ^ (rotE >> 11) ^ (rotE >> 25))
                + (g ^ (e & (f ^ g)))
                + constant
                + words[index];
            ulong t2 = ((rotA >> 2) ^ (rotA >> 13) ^ (rotA >> 22))
                + ((a & b) | (c & (a | b)));

            h = g;
            g = f;
            f = e;
            e = (d + t1) & U32Mask;
            d = c;
            c = b;
            b = a;
            a = (t1 + t2) & U32Mask;
        }

        return [a, b, c, d, e, f, g, h];
    }

    private static ulong[] CustomSha256Init(ReadOnlySpan<byte> data7)
    {
        var words = new List<ulong>(64);
        for (int i = 0; i < 14; i++) words.Add(0UL);

        ulong w14 = ((ulong)data7[0] << 16) | ((ulong)data7[1] << 8) | data7[2];
        ulong w15 = BinaryPrimitives.ReadUInt32BigEndian(data7[3..7]);
        words.Add(w14);
        words.Add(w15);

        for (int index = 16; index < 30; index++)
        {
            ulong value = Sha256Schedule[index - 16];
            if (index - 2 >= 14)
            {
                value += index == 16
                    ? (Sigma1(words[index - 2]) ^ Sha256Sigma1Adjustment)
                    : Sigma1(words[index - 2]);
            }
            if (index - 7 >= 14)
            {
                value += words[index - 7];
            }
            if (index - 15 >= 14)
            {
                value += index == 29
                    ? (Sigma0(words[index - 15]) ^ Sha256Sigma0Adjustment)
                    : Sigma0(words[index - 15]);
            }
            words.Add(value & U32Mask);
        }

        words.Add((Sigma1(words[28]) + words[23] + Sigma0(words[15]) + words[14] + Sha256Adjustment - Sha256RoundConstants[14]) & U32Mask);
        ExpandSha256Schedule(words, 31);

        var working = Sha256Rounds(Sha256State, words, 14);
        var result = new ulong[8];
        for (int i = 0; i < 8; i++)
        {
            result[i] = (Sha256Initial[i] + working[i]) & U32Mask;
        }
        return result;
    }

    private static byte[] CustomSha256Digest(byte[] data)
    {
        int length = 57 + data.Length;
        int zeroPadLen = ((55 - length) % 64 + 64) % 64;
        int tailLen = data.Length - 7;

        var padded = new byte[tailLen + 1 + zeroPadLen + 8];
        Buffer.BlockCopy(data, 7, padded, 0, tailLen);
        padded[tailLen] = 0x80;
        BinaryPrimitives.WriteUInt64BigEndian(padded.AsSpan(padded.Length - 8), (ulong)length * 8UL);

        ulong[] state = CustomSha256Init(data.AsSpan(0, 7));
        for (int offset = 0; offset < padded.Length; offset += 64)
        {
            var words = new List<ulong>(64);
            for (int i = 0; i < 16; i++)
            {
                words.Add(BinaryPrimitives.ReadUInt32BigEndian(padded.AsSpan(offset + i * 4, 4)));
            }
            ExpandSha256Schedule(words, 16);
            var working = Sha256Rounds(state, words, 0);
            for (int i = 0; i < 8; i++)
            {
                state[i] = (state[i] + working[i]) & U32Mask;
            }
        }

        var output = new byte[32];
        for (int i = 0; i < 8; i++)
        {
            BinaryPrimitives.WriteUInt32BigEndian(output.AsSpan(i * 4, 4), (uint)state[i]);
        }
        return output;
    }

    private static (uint, uint) Cs64Digest(byte[] data, byte[] digest)
    {
        ulong keyA = BinaryPrimitives.ReadUInt32LittleEndian(digest.AsSpan(0, 4)) | 1UL;
        ulong keyB = BinaryPrimitives.ReadUInt32LittleEndian(digest.AsSpan(4, 4)) | 1UL;
        ulong factor0 = (keyA * Cs64Factor) & U32Mask;
        ulong factor1 = (keyB * Cs64Factor) & U32Mask;

        var terms = new List<ulong>(32);
        var offsets = new List<ulong>(32);

        for (int i = 0; i < Cs64Coefficients.Length; i++)
        {
            ulong factor = (i % 2 == 0) ? factor0 : factor1;
            terms.Add((Cs64Coefficients[i].Coeff * factor) & U32Mask);
            offsets.Add(Cs64Coefficients[i].Offset);
        }

        int rawLen = 1 + data.Length;
        int paddedLen = (rawLen + 3) & ~3;
        var padded = new byte[paddedLen];
        Buffer.BlockCopy(data, 0, padded, 1, data.Length);

        var dataWords = new List<ulong>(paddedLen / 4 + 1);
        for (int i = 0; i < paddedLen; i += 4)
        {
            dataWords.Add(BinaryPrimitives.ReadUInt32LittleEndian(padded.AsSpan(i, 4)));
        }
        if (dataWords.Count % 2 != 0)
        {
            dataWords.Add(0UL);
        }

        for (int index = 0; index < dataWords.Count; index++)
        {
            ulong word = dataWords[index];
            ulong term = word * (index % 2 == 0 ? keyA : keyB);
            ulong offset = Rol16(word) * (index % 2 == 0 ? 0xEF0569FBUL : 0xC31713DBUL);
            if (index == 0)
            {
                term += Cs64Adjustment0 * factor0;
                offset += Cs64Adjustment1;
            }
            terms.Add(term & U32Mask);
            offsets.Add(offset & U32Mask);
        }

        ulong swapAcc = 0, swapLast = 0, state = 0, acc = 0;
        for (int index = 0; index < terms.Count; index += 2)
        {
            ulong x = terms[index];
            ulong y = terms[index + 1];

            ulong t = Rol16((offsets[index] + x) & U32Mask);
            ulong q = (t * 0x76F50F34UL) & U32Mask;
            swapAcc += (Rol16(q) * 0xC3EFEA97UL + q) & U32Mask;

            t = Rol16((offsets[index + 1] + y) & U32Mask);
            q = (t * 0x1881CE3CUL) & U32Mask;
            swapLast = (Rol16(q) * 0x35BD1EC9UL + q) & U32Mask;
            swapAcc = (swapAcc + swapLast) & U32Mask;

            state = (state * keyA + x) & U32Mask;
            state = (Rol16(state) * 0xCF98B111UL) & U32Mask;
            state = (Rol16(state) * 0x87085B9FUL) & U32Mask;
            state = (Rol16(state) * 0x12CEB96DUL) & U32Mask;
            state = (Rol16(state) * 0x257E1D83UL) & U32Mask;
            acc += state;

            t = (state * keyB + y) & U32Mask;
            t = (Rol16(t) * 0xA27416F5UL) & U32Mask;
            t = (Rol16(t) * 0xD38396FFUL) & U32Mask;
            state = (Rol16((Rol16(t) * 0x7C932B89UL) & U32Mask) * 0xBFA49F69UL) & U32Mask;
            acc = (acc + state) & U32Mask;
        }

        return ((uint)((swapLast ^ state) & U32Mask), (uint)((swapAcc ^ acc) & U32Mask));
    }

    private Task SpeakWithOfflineSapiAsync(string text, CancellationToken cancellationToken)
    {
        TaskCompletionSource<bool> tcs;
        lock (_speechLock)
        {
            _synthesizer.SpeakAsyncCancelAll();
            _currentSpeechTcs?.TrySetCanceled();

            tcs = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            _currentSpeechTcs = tcs;

            if (cancellationToken.CanBeCanceled)
            {
                cancellationToken.Register(() => StopSpeaking());
            }

            _synthesizer.SpeakAsync(text);
        }

        return tcs.Task;
    }

    /// <summary>
    /// Immediately interrupts and stops any ongoing speech (Barge-In support).
    /// </summary>
    public void StopSpeaking()
    {
        lock (_speechLock)
        {
            _isSpeaking = false;

            try { _neuralTtsCts?.Cancel(); } catch { }
            try { _neuralWaveOut?.Stop(); } catch { }

            try
            {
                if (_synthesizer.State == SynthesizerState.Speaking)
                {
                    _synthesizer.SpeakAsyncCancelAll();
                }
            }
            catch { }
            finally
            {
                _currentSpeechTcs?.TrySetResult(false);
                _currentSpeechTcs = null;
            }
        }
    }

    private void OnSpeakCompleted(object? sender, SpeakCompletedEventArgs e)
    {
        lock (_speechLock)
        {
            _isSpeaking = false;
            _currentSpeechTcs?.TrySetResult(!e.Cancelled);
            _currentSpeechTcs = null;
        }
    }

    private void TrySelectArabicVoice()
    {
        try
        {
            var arabicVoice = _synthesizer.GetInstalledVoices()
                .Select(v => v.VoiceInfo)
                .FirstOrDefault(v => v.Culture.TwoLetterISOLanguageName.Equals("ar", StringComparison.OrdinalIgnoreCase));

            if (arabicVoice != null)
            {
                _synthesizer.SelectVoice(arabicVoice.Name);
            }
            else
            {
                _synthesizer.SelectVoiceByHints(VoiceGender.NotSet, VoiceAge.NotSet, 0, new CultureInfo("ar-EG"));
            }
        }
        catch { }
    }

    private static void InjectOneCoreVoices(SpeechSynthesizer synthesizer)
    {
        try
        {
            var assembly = typeof(SpeechSynthesizer).Assembly;
            var voiceSynthesizerProperty = typeof(SpeechSynthesizer).GetProperty(
                "VoiceSynthesizer",
                BindingFlags.Instance | BindingFlags.NonPublic);

            var voiceSynthesizer = voiceSynthesizerProperty?.GetValue(synthesizer);
            if (voiceSynthesizer == null)
                return;

            var installedVoicesField = voiceSynthesizer.GetType().GetField(
                "_installedVoices",
                BindingFlags.Instance | BindingFlags.NonPublic);

            if (installedVoicesField?.GetValue(voiceSynthesizer) is not IList installedVoices)
                return;

            var otcType = assembly.GetType("System.Speech.Internal.ObjectTokens.ObjectTokenCategory");
            var tokenType = assembly.GetType("System.Speech.Internal.ObjectTokens.ObjectToken");
            if (otcType == null || tokenType == null)
                return;

            var createMethod = otcType.GetMethod(
                "Create",
                BindingFlags.Static | BindingFlags.NonPublic | BindingFlags.Public,
                null,
                [typeof(string)],
                null);

            using var otc = createMethod?.Invoke(null, [@"HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Speech_OneCore\Voices"]) as IDisposable;
            if (otc == null)
                return;

            var findMatchingTokensMethod = otcType.GetMethod(
                "FindMatchingTokens",
                BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public,
                null,
                [typeof(string), typeof(string)],
                null);

            if (findMatchingTokensMethod?.Invoke(otc, [null, null]) is not IList tokens)
                return;

            var voiceInfoCtor = typeof(VoiceInfo).GetConstructor(
                BindingFlags.Instance | BindingFlags.NonPublic,
                null,
                [tokenType],
                null);

            var installedVoiceCtor = typeof(InstalledVoice).GetConstructor(
                BindingFlags.Instance | BindingFlags.NonPublic,
                null,
                [voiceSynthesizer.GetType(), typeof(VoiceInfo)],
                null);

            if (voiceInfoCtor == null || installedVoiceCtor == null)
                return;

            foreach (var token in tokens)
            {
                if (token == null)
                    continue;

                var attributesProperty = tokenType.GetProperty(
                    "Attributes",
                    BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public);

                if (attributesProperty?.GetValue(token) == null)
                    continue;

                var voiceInfo = (VoiceInfo)voiceInfoCtor.Invoke([token]);
                var installedVoice = installedVoiceCtor.Invoke([voiceSynthesizer, voiceInfo]);
                installedVoices.Add(installedVoice);
            }
        }
        catch { }
    }

    public void Dispose()
    {
        StopSpeaking();
        try
        {
            _piperVoice?.Dispose();
            if (_voiceTutServerProcess is { HasExited: false })
            {
                _voiceTutServerProcess.Kill(entireProcessTree: true);
            }
            _voiceTutServerProcess?.Dispose();
        }
        catch { }

        _httpClient.Dispose();
        _synthesizer.SpeakCompleted -= OnSpeakCompleted;
        _synthesizer.Dispose();
        GC.SuppressFinalize(this);
    }

    private sealed class VoiceTutSpeechRequest
    {
        [JsonPropertyName("model")]
        public string Model { get; set; } = "voicetut";

        [JsonPropertyName("input")]
        public string Input { get; set; } = string.Empty;

        [JsonPropertyName("voice")]
        public string Voice { get; set; } = "Rana";

        [JsonPropertyName("language")]
        public string Language { get; set; } = "arz";

        [JsonPropertyName("num_inference_steps")]
        public int NumInferenceSteps { get; set; } = 12;
    }
}
