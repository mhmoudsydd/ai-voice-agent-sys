using System.IO;
using System.Text;
using System.Text.RegularExpressions;
using NAudio.Wave;
using Whisper.net;

namespace Ai_Voice_Agent_Floating.Services;

public class AudioService : IDisposable
{
    private readonly string _whisperModelPath;
    private WhisperFactory? _whisperFactory;
    private WhisperProcessor? _whisperProcessor;
    private readonly object _processorLock = new();

    // Manual recording fields
    private WaveIn? _waveIn;
    private WaveFileWriter? _waveWriter;
    private TaskCompletionSource<bool>? _recordingStoppedTcs;
    private bool _isRecording;

    // Live VAD (Voice Activity Detection) fields
    private WaveIn? _liveWaveIn;
    private MemoryStream? _utterancePcmStream;
    private readonly Queue<byte[]> _preRollBuffer = new();
    private readonly object _vadLock = new();
    private bool _isLiveMode;
    private bool _isPausedForAgentOutput;
    private bool _isUserSpeaking;
    private DateTime _speechStartTime;
    private DateTime _lastVoiceActivityTime;
    private DateTime _ignoreMicUntilUtc = DateTime.MinValue;
    private double _ambientNoiseRms = 0.008;

    // Fast VAD tuning constants (16kHz, 16-bit Mono, 50ms chunks)
    private const double MinSpeechStartThreshold = 0.028;
    private const double MinSpeechContinueThreshold = 0.018;
    private static readonly TimeSpan SilenceTimeout = TimeSpan.FromMilliseconds(750);
    private static readonly TimeSpan MinSpeechDuration = TimeSpan.FromMilliseconds(450);
    private static readonly TimeSpan MaxSpeechDuration = TimeSpan.FromSeconds(10);
    private const int MaxPreRollChunks = 10; // 500ms pre-roll buffer

    // Known Whisper Arabic YouTube subtitle hallucinations to strip automatically
    private static readonly string[] WhisperHallucinationPhrases =
    [
        "ترجمة نانسي قنقر",
        "ترجمه نانسي قنقر",
        "نانسي قنقر",
        "اشتركوا في القناة",
        "لا تنسوا الاشتراك",
        "ترجمة وتحرير",
        "موسيقى"
    ];

    public event Action<double>? AudioLevelChanged;
    public event Action? SpeechStarted;
    /// <summary>(wav file path, true when the user spoke while the agent's own voice was playing)</summary>
    public event Func<string, bool, Task>? UtteranceCaptured;

    public bool IsLiveMode => _isLiveMode;
    public bool IsUserSpeaking => _isUserSpeaking;

    /// <summary>
    /// true: the microphone stays on while the agent speaks, so a new question can be asked and queued.
    /// false: old behaviour, the microphone is muted while the agent thinks / speaks (for very loud speakers).
    /// </summary>
    public bool ListenWhileSpeaking { get; set; } = true;

    // While the agent's own voice comes out of the speakers, a much louder sound is needed to start a recording
    private const double EchoGuardStartMultiplier = 2.5;
    private volatile bool _isAgentSpeaking;
    private bool _utteranceOverlappedAgent;
    private readonly SemaphoreSlim _transcribeLock = new(1, 1); // Whisper's processor is not thread-safe

    private readonly int _gpuDevice;
    private string _whisperPrompt = BaseWhisperPrompt;

    // Generic Egyptian question phrasing; database concepts are appended dynamically via SetVocabularyHint.
    private const string BaseWhisperPrompt =
        "لهجة مصرية عامية: عايز أعرف عندنا كام؟ ممكن تقولي اسمهم إيه؟ إيه هي أسمائهم؟ طب وفي ده كام؟ وكام واحد منهم؟";

    public AudioService(string whisperModelPath = "ggml-large-v3-turbo-q5_0.bin", int gpuDevice = 1)
    {
        _whisperModelPath = ResolveModelPath(whisperModelPath);
        _gpuDevice = gpuDevice;
    }

    /// <summary>
    /// Biases Whisper towards the connected database's own vocabulary (table concepts + entity names),
    /// so names like branches/warehouses/products are transcribed correctly. Must be called before the model loads.
    /// </summary>
    public void SetVocabularyHint(IEnumerable<string> terms)
    {
        var hint = string.Join("، ", terms.Where(t => !string.IsNullOrWhiteSpace(t)));
        var prompt = string.IsNullOrWhiteSpace(hint) ? BaseWhisperPrompt : $"{BaseWhisperPrompt} {hint}";

        // Whisper's prompt window is ~224 tokens; keep it short
        _whisperPrompt = prompt.Length > 350 ? prompt[..350] : prompt;

        if (_whisperProcessor != null)
        {
            Console.WriteLine("[Whisper] الموديل محمل بالفعل — مفردات قاعدة البيانات الجديدة هتتطبق بعد إعادة تشغيل البرنامج.");
        }
    }

    private static string ResolveModelPath(string modelFileName)
    {
        if (File.Exists(modelFileName))
            return Path.GetFullPath(modelFileName);

        var baseDirCandidate = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, modelFileName);
        if (File.Exists(baseDirCandidate))
            return baseDirCandidate;

        var projectRootCandidate = Path.GetFullPath(Path.Combine(AppDomain.CurrentDomain.BaseDirectory, @"..\..\..", modelFileName));
        if (File.Exists(projectRootCandidate))
            return projectRootCandidate;

        return modelFileName;
    }

    public void WarmUp()
    {
        var processor = GetOrCreateProcessor();
        // Run a tiny 0.2s silent warmup pass so Vulkan shaders compile on startup instead of on the first question!
        try
        {
            var warmupWavPath = Path.Combine(Path.GetTempPath(), "whisper_gpu_warmup.wav");
            using (var writer = new WaveFileWriter(warmupWavPath, new WaveFormat(16000, 16, 1)))
            {
                var silence = new byte[6400];
                writer.Write(silence, 0, silence.Length);
            }
            using var fs = File.OpenRead(warmupWavPath);
            var enumerator = processor.ProcessAsync(fs).GetAsyncEnumerator();
            while (enumerator.MoveNextAsync().AsTask().GetAwaiter().GetResult()) { }
            enumerator.DisposeAsync().AsTask().GetAwaiter().GetResult();
            File.Delete(warmupWavPath);
            Console.WriteLine("⚡ [Whisper] GPU Shaders warmed up — ready for instant transcription!");
        }
        catch { }
    }

    private WhisperProcessor GetOrCreateProcessor()
    {
        if (_whisperProcessor != null)
            return _whisperProcessor;

        lock (_processorLock)
        {
            if (_whisperProcessor != null)
                return _whisperProcessor;

            if (!File.Exists(_whisperModelPath))
                throw new FileNotFoundException($"Whisper model file '{_whisperModelPath}' was not found.", _whisperModelPath);

            Console.WriteLine($"[Whisper] Loading model: {Path.GetFileName(_whisperModelPath)} on GPU (Device {_gpuDevice})...");
            Whisper.net.LibraryLoader.RuntimeOptions.RuntimeLibraryOrder =
            [
                Whisper.net.LibraryLoader.RuntimeLibrary.Vulkan,
                Whisper.net.LibraryLoader.RuntimeLibrary.Cpu
            ];

            _whisperFactory = WhisperFactory.FromPath(_whisperModelPath, new WhisperFactoryOptions
            {
                UseGpu = true,
                UseFlashAttention = true,
                GpuDevice = _gpuDevice // configurable via agentsettings.json "GpuDevice"
            });
            Console.WriteLine($"[Whisper] Active Runtime: {Whisper.net.LibraryLoader.RuntimeOptions.LoadedLibrary} (GPU Device {_gpuDevice})");
            Console.WriteLine($"[Whisper] Prompt: {_whisperPrompt}");

            _whisperProcessor = _whisperFactory.CreateBuilder()
                .WithLanguage("ar")
                .WithPrompt(_whisperPrompt)
                .WithNoContext()
                .WithTemperature(0f)
                .WithTemperatureInc(0f)
                .WithBeamSearchSamplingStrategy(beam => beam.WithBeamSize(3))
                .WithThreads(4)
                .Build();

            Console.WriteLine("[Whisper] Model loaded.");
            return _whisperProcessor;
        }
    }

    /// <summary>
    /// Mutes microphone VAD while the agent is processing or speaking so laptop speakers never trigger self-echo loops.
    /// When unmuted, applies a short 400ms echo-decay cooldown.
    /// </summary>
    public void SetAgentBusyOrSpeakingState(bool isBusyOrSpeaking)
    {
        lock (_vadLock)
        {
            if (ListenWhileSpeaking)
            {
                // Keep listening: the user may ask the next question while the agent talks.
                // Only the speech-start threshold is raised (echo guard), see OnLiveDataAvailable.
                _isAgentSpeaking = isBusyOrSpeaking;
                if (isBusyOrSpeaking && _isUserSpeaking)
                    _utteranceOverlappedAgent = true;
                if (!isBusyOrSpeaking && !_isUserSpeaking)
                {
                    _preRollBuffer.Clear();
                    _ignoreMicUntilUtc = DateTime.UtcNow.AddMilliseconds(300); // speaker echo tail
                }
                return;
            }

            _isPausedForAgentOutput = isBusyOrSpeaking;
            if (isBusyOrSpeaking)
            {
                _isUserSpeaking = false;
                _utterancePcmStream?.Dispose();
                _utterancePcmStream = null;
                _preRollBuffer.Clear();
            }
            else
            {
                _preRollBuffer.Clear();
                _ignoreMicUntilUtc = DateTime.UtcNow.AddMilliseconds(400);
            }
        }
    }

    public void StartLiveListening()
    {
        if (_isLiveMode)
            return;

        try
        {
            _ = Task.Run(() =>
            {
                try { GetOrCreateProcessor(); } catch (Exception ex) { Console.WriteLine($"[Whisper Error] {ex.Message}"); }
            });

            _isPausedForAgentOutput = false;
            _isUserSpeaking = false;
            _ambientNoiseRms = 0.008;
            _preRollBuffer.Clear();

            _liveWaveIn = new WaveIn
            {
                DeviceNumber = 0,
                WaveFormat = new WaveFormat(16000, 16, 1),
                BufferMilliseconds = 50
            };

            _liveWaveIn.DataAvailable += OnLiveDataAvailable;
            _liveWaveIn.StartRecording();
            _isLiveMode = true;
            Console.WriteLine("🟢 [Live Mode] الميكروفون يستمع الآن... تكلم مباشرة (واضغط على الزر في أي وقت لمقاطعة المساعد).");
        }
        catch (Exception ex)
        {
            StopLiveListening();
            throw new InvalidOperationException($"Failed to start live listening: {ex.Message}", ex);
        }
    }

    public void StopLiveListening()
    {
        _isLiveMode = false;
        _isUserSpeaking = false;
        _isPausedForAgentOutput = false;

        if (_liveWaveIn != null)
        {
            try
            {
                _liveWaveIn.DataAvailable -= OnLiveDataAvailable;
                _liveWaveIn.StopRecording();
            }
            catch { }
            finally
            {
                _liveWaveIn.Dispose();
                _liveWaveIn = null;
            }
        }

        lock (_vadLock)
        {
            _utterancePcmStream?.Dispose();
            _utterancePcmStream = null;
            _preRollBuffer.Clear();
        }

        Console.WriteLine("⚪ [Live Mode] تم إيقاف الاستماع المباشر.");
    }

    public void CommitCurrentUtteranceNow()
    {
        lock (_vadLock)
        {
            if (!_isUserSpeaking)
                return;

            FinalizeAndDispatchUtterance();
        }
    }

    private void OnLiveDataAvailable(object? sender, WaveInEventArgs e)
    {
        if (!_isLiveMode || e.BytesRecorded == 0)
        {
            AudioLevelChanged?.Invoke(0);
            return;
        }

        var now = DateTime.UtcNow;

        lock (_vadLock)
        {
            // Ignore microphone while agent is thinking/speaking or during the 400ms speaker echo cooldown
            if (_isPausedForAgentOutput || now < _ignoreMicUntilUtc)
            {
                AudioLevelChanged?.Invoke(0);
                return;
            }

            double rms = CalculateRmsLevel(e.Buffer, e.BytesRecorded);
            AudioLevelChanged?.Invoke(rms);

            double startThreshold = Math.Max(MinSpeechStartThreshold, _ambientNoiseRms * 2.5);
            double continueThreshold = Math.Max(MinSpeechContinueThreshold, _ambientNoiseRms * 1.8);
            if (_isAgentSpeaking)
            {
                startThreshold *= EchoGuardStartMultiplier;
                if (_isUserSpeaking)
                    _utteranceOverlappedAgent = true;
            }

            if (!_isUserSpeaking)
            {
                var chunkCopy = new byte[e.BytesRecorded];
                Buffer.BlockCopy(e.Buffer, 0, chunkCopy, 0, e.BytesRecorded);
                _preRollBuffer.Enqueue(chunkCopy);
                while (_preRollBuffer.Count > MaxPreRollChunks)
                {
                    _preRollBuffer.Dequeue();
                }

                if (rms >= startThreshold)
                {
                    _isUserSpeaking = true;
                    _utteranceOverlappedAgent = _isAgentSpeaking;
                    _speechStartTime = now;
                    _lastVoiceActivityTime = now;

                    _utterancePcmStream?.Dispose();
                    _utterancePcmStream = new MemoryStream();

                    while (_preRollBuffer.Count > 0)
                    {
                        var preChunk = _preRollBuffer.Dequeue();
                        _utterancePcmStream.Write(preChunk, 0, preChunk.Length);
                    }

                    _utterancePcmStream.Write(e.Buffer, 0, e.BytesRecorded);
                    Console.WriteLine($"🎙️ [VAD] تم التقاط صوتك (RMS={rms:F3})...");
                    SpeechStarted?.Invoke();
                }
                else
                {
                    _ambientNoiseRms = (_ambientNoiseRms * 0.95) + (rms * 0.05);
                }
            }
            else
            {
                _utterancePcmStream?.Write(e.Buffer, 0, e.BytesRecorded);

                if (rms >= continueThreshold)
                {
                    _lastVoiceActivityTime = now;
                }

                bool silenceReached = (now - _lastVoiceActivityTime) >= SilenceTimeout;
                bool maxDurationReached = (now - _speechStartTime) >= MaxSpeechDuration;

                if (silenceReached || maxDurationReached)
                {
                    FinalizeAndDispatchUtterance();
                }
            }
        }
    }

    private void FinalizeAndDispatchUtterance()
    {
        var speechDuration = DateTime.UtcNow - _speechStartTime;
        var rawPcmBytes = _utterancePcmStream?.ToArray();
        _utterancePcmStream?.Dispose();
        _utterancePcmStream = null;
        _isUserSpeaking = false;
        bool overlappedAgent = _utteranceOverlappedAgent || _isAgentSpeaking;
        _utteranceOverlappedAgent = false;

        // Require at least 0.65s total speech window (or > 10KB PCM) so short clicks/coughs are ignored
        if (speechDuration >= MinSpeechDuration && rawPcmBytes is { Length: > 12000 })
        {
            if (!ListenWhileSpeaking)
                _isPausedForAgentOutput = true;
            Console.WriteLine(overlappedAgent
                ? $"✅ [VAD] سمعتك وأنا بتكلم ({speechDuration.TotalSeconds:F1} ثانية) — هشوف ده سؤال جديد ولا صدى صوتي..."
                : $"✅ [VAD] انتهى الكلام ({speechDuration.TotalSeconds:F1} ثانية) — جاري المعالجة الفورية...");
            var completedFilePath = Path.Combine(
                Path.GetTempPath(),
                $"live_utterance_{Guid.NewGuid():N}.wav");

            WriteNormalizedWavFile(completedFilePath, rawPcmBytes);

            _ = Task.Run(async () =>
            {
                try
                {
                    if (UtteranceCaptured != null)
                    {
                        await UtteranceCaptured.Invoke(completedFilePath, overlappedAgent);
                    }
                }
                finally
                {
                    try { File.Delete(completedFilePath); } catch { }
                    if (_isLiveMode && !ListenWhileSpeaking)
                    {
                        SetAgentBusyOrSpeakingState(false);
                        Console.WriteLine("🟢 [Live Mode] جاهز لسماع سؤالك التالي...");
                    }
                }
            });
        }
    }

    private static void WriteNormalizedWavFile(string outputPath, byte[] pcmBytes)
    {
        short maxAbs = 1;

        for (int i = 0; i < pcmBytes.Length - 1; i += 2)
        {
            short sample = BitConverter.ToInt16(pcmBytes, i);
            short abs = sample == short.MinValue ? short.MaxValue : Math.Abs(sample);
            if (abs > maxAbs)
            {
                maxAbs = abs;
            }
        }

        double gain = Math.Min(5.0, 26000.0 / maxAbs);
        if (gain > 1.05)
        {
            for (int i = 0; i < pcmBytes.Length - 1; i += 2)
            {
                short sample = BitConverter.ToInt16(pcmBytes, i);
                int amplified = (int)(sample * gain);
                short clamped = (short)Math.Clamp(amplified, short.MinValue, short.MaxValue);
                pcmBytes[i] = (byte)(clamped & 0xFF);
                pcmBytes[i + 1] = (byte)((clamped >> 8) & 0xFF);
            }
        }

        using var writer = new WaveFileWriter(outputPath, new WaveFormat(16000, 16, 1));
        writer.Write(pcmBytes, 0, pcmBytes.Length);

        var silencePadding = new byte[3200]; // 100ms silence padding
        writer.Write(silencePadding, 0, silencePadding.Length);
        writer.Flush();
    }

    private static double CalculateRmsLevel(byte[] buffer, int bytesRecorded)
    {
        long sumSquares = 0;
        int sampleCount = bytesRecorded / 2;
        if (sampleCount == 0)
            return 0;

        for (int i = 0; i < bytesRecorded - 1; i += 2)
        {
            short sample = BitConverter.ToInt16(buffer, i);
            sumSquares += (long)sample * sample;
        }

        double meanSquare = (double)sumSquares / sampleCount;
        return Math.Sqrt(meanSquare) / 32768.0;
    }

    public void StartRecording(string outputFilePath)
    {
        if (string.IsNullOrWhiteSpace(outputFilePath))
            throw new ArgumentException("Output file path cannot be null or empty.", nameof(outputFilePath));

        if (_isRecording)
            throw new InvalidOperationException("Recording is already in progress.");

        try
        {
            var directory = Path.GetDirectoryName(outputFilePath);
            if (!string.IsNullOrWhiteSpace(directory) && !Directory.Exists(directory))
            {
                Directory.CreateDirectory(directory);
            }

            _recordingStoppedTcs = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);

            _waveIn = new WaveIn
            {
                DeviceNumber = 0,
                WaveFormat = new WaveFormat(16000, 16, 1),
                BufferMilliseconds = 50
            };

            _waveWriter = new WaveFileWriter(outputFilePath, _waveIn.WaveFormat);

            _waveIn.DataAvailable += OnDataAvailable;
            _waveIn.RecordingStopped += OnRecordingStopped;

            _waveIn.StartRecording();
            _isRecording = true;
        }
        catch (Exception ex)
        {
            CleanupRecordingResources();
            throw new InvalidOperationException($"Failed to start audio recording: {ex.Message}", ex);
        }
    }

    public void StopRecording()
    {
        if (!_isRecording || _waveIn == null)
            return;

        try
        {
            _waveIn.StopRecording();
            _recordingStoppedTcs?.Task.Wait(TimeSpan.FromSeconds(2));
        }
        catch (Exception ex)
        {
            throw new InvalidOperationException($"Failed to stop audio recording cleanly: {ex.Message}", ex);
        }
        finally
        {
            CleanupRecordingResources();
        }
    }

    public async Task<string> TranscribeAudioAsync(string audioFilePath)
    {
        if (string.IsNullOrWhiteSpace(audioFilePath))
            throw new ArgumentException("Audio file path cannot be null or empty.", nameof(audioFilePath));

        if (!File.Exists(audioFilePath))
            throw new FileNotFoundException("Recorded audio file was not found.", audioFilePath);

        // A queued question can arrive while the previous one is still being transcribed
        await _transcribeLock.WaitAsync();
        try
        {
            var processor = GetOrCreateProcessor();

            await using var fileStream = File.OpenRead(audioFilePath);
            var transcriptBuilder = new StringBuilder();

            await foreach (var segment in processor.ProcessAsync(fileStream))
            {
                if (!string.IsNullOrWhiteSpace(segment.Text))
                {
                    transcriptBuilder.Append(segment.Text.Trim()).Append(' ');
                }
            }

            return CleanTranscript(transcriptBuilder.ToString());
        }
        catch (Exception ex)
        {
            throw new InvalidOperationException($"Failed to transcribe audio with Whisper: {ex.Message}", ex);
        }
        finally
        {
            _transcribeLock.Release();
        }
    }

    /// <summary>
    /// Detects Whisper's classic failure mode: the same word/phrase repeated over and over.
    /// </summary>
    private static bool IsRepetitionHallucination(string text)
    {
        // Same phrase (1-40 chars) repeated 3+ times in a row, separated by commas/spaces
        if (Regex.IsMatch(text, @"(\S.{0,39}?)(?:[\s،,.]+\1){2,}"))
            return true;

        // Very few distinct words compared to the total (e.g. 30 words but only 2 distinct)
        var words = text.Split([' ', '،', ',', '.', '؟', '?'], StringSplitOptions.RemoveEmptyEntries);
        return words.Length >= 8 && words.Distinct().Count() * 3 < words.Length;
    }

    private static string CleanTranscript(string rawText)
    {
        if (string.IsNullOrWhiteSpace(rawText))
            return string.Empty;

        var cleaned = rawText.Trim();

        // Whisper repetition loop on noise/silence (e.g. "كريم حسن، كريم حسن، كريم حسن، ...") — not real speech, ignore it
        if (IsRepetitionHallucination(cleaned))
        {
            Console.WriteLine("[Whisper] تم تجاهل كلام متكرر غير حقيقي (هلوسة من الدوشة).");
            return string.Empty;
        }

        foreach (var phrase in WhisperHallucinationPhrases)
        {
            cleaned = cleaned.Replace(phrase, "", StringComparison.OrdinalIgnoreCase);
        }

        // Normalize common Whisper MSA-to-Egyptian phonetic misinterpretations:
        // When an Egyptian speaker says "مكنة" (makana), "بمستودع", or "تقولي اسمهم إيه", MSA Whisper often writes "مكانة", "بالمستعودة على", or "تقول لسمو مي".
        cleaned = Regex.Replace(cleaned, @"\b(ال)?مكان[ةه]\b", "${1}ماكينة", RegexOptions.IgnoreCase);
        cleaned = Regex.Replace(cleaned, @"\b(ال)?مكن[ةه]\b", "${1}ماكينة", RegexOptions.IgnoreCase);
        cleaned = Regex.Replace(cleaned, @"\b(ال)?مباعات\b", "${1}مبيعات", RegexOptions.IgnoreCase);
        cleaned = Regex.Replace(cleaned, @"\b[إأآا]جمال(?:ي)?\b", "إجمالي", RegexOptions.IgnoreCase);
        cleaned = Regex.Replace(cleaned, @"\b(?:ب)?(?:ال)?مستعود[ةه](?:\s+على)?\b", "بمستودع", RegexOptions.IgnoreCase);
        cleaned = Regex.Replace(cleaned, @"تقول(?:ي|\s+لي)?\s+ل?سمو(?:\s*م[ييه]|\s*هم)?", "تقولي اسمهم إيه", RegexOptions.IgnoreCase);
        cleaned = Regex.Replace(cleaned, @"\bلسمو\s*م[ييه]\b", "اسمهم إيه", RegexOptions.IgnoreCase);
        cleaned = Regex.Replace(cleaned, @"\bسأخبرك\b", "عايز أعرف", RegexOptions.IgnoreCase);
        cleaned = Regex.Replace(cleaned, @"\bفي التابيز(?:\s+عني)?\b", "في الداتا بيز", RegexOptions.IgnoreCase);

        // Collapse multiple spaces
        cleaned = Regex.Replace(cleaned, @"\s+", " ").Trim();
        return cleaned;
    }

    private void OnDataAvailable(object? sender, WaveInEventArgs e)
    {
        try
        {
            _waveWriter?.Write(e.Buffer, 0, e.BytesRecorded);
            _waveWriter?.Flush();
        }
        catch { }
    }

    private void OnRecordingStopped(object? sender, StoppedEventArgs e)
    {
        CleanupRecordingResources();
        _recordingStoppedTcs?.TrySetResult(true);
    }

    private void CleanupRecordingResources()
    {
        _isRecording = false;

        if (_waveIn != null)
        {
            _waveIn.DataAvailable -= OnDataAvailable;
            _waveIn.RecordingStopped -= OnRecordingStopped;
            _waveIn.Dispose();
            _waveIn = null;
        }

        if (_waveWriter != null)
        {
            _waveWriter.Dispose();
            _waveWriter = null;
        }
    }

    public void Dispose()
    {
        StopLiveListening();
        CleanupRecordingResources();
        _whisperProcessor?.Dispose();
        _whisperFactory?.Dispose();
        GC.SuppressFinalize(this);
    }
}
