using System.IO;
using System.Text;
using System.Text.Json;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace Ai_Voice_Agent_Floating.Services;

/// <summary>
/// Small, fast offline voice (Piper / VITS exported to ONNX) that runs on the CPU of any device — no GPU, no internet.
/// Uses EgyptianPhonemizer ("tashkeel-v2" / "tashkeel-v1") to convert Egyptian Arabic into pure Egyptian Colloquial IPA.
/// </summary>
public sealed class PiperVoice : IDisposable
{
    private static readonly Dictionary<char, string> EgyptianIpa = new()
    {
        ['ا'] = "a", ['أ'] = "ʔ", ['إ'] = "ʔ", ['آ'] = "ʔa", ['ٱ'] = "a", ['ء'] = "ʔ", ['ؤ'] = "ʔ", ['ئ'] = "ʔ",
        ['ب'] = "b", ['ت'] = "t", ['ث'] = "s", ['ج'] = "ɡ", ['ح'] = "ħ", ['خ'] = "x", ['د'] = "d", ['ذ'] = "z", ['ر'] = "r",
        ['ز'] = "z", ['س'] = "s", ['ش'] = "ʃ", ['ص'] = "sˤ", ['ض'] = "dˤ", ['ط'] = "tˤ", ['ظ'] = "zˤ", ['ع'] = "ʕ", ['غ'] = "ɣ",
        ['ف'] = "f", ['ق'] = "ʔ", ['ك'] = "k", ['ل'] = "l", ['م'] = "m", ['ن'] = "n", ['ه'] = "h", ['ة'] = "a", ['و'] = "w",
        ['ي'] = "j", ['ى'] = "a", ['پ'] = "b", ['چ'] = "ɡ", ['ڤ'] = "v",
        [' '] = " ", ['،'] = ",", [','] = ",", ['؟'] = "?", ['?'] = "?", ['.'] = ".", ['!'] = "!", ['؛'] = ",", [':'] = ",", ['-'] = " ",
    };

    // Fallback when a symbol is missing or untrained in a specific Piper checkpoint's phoneme_id_map / phoneme_counts
    private static readonly Dictionary<char, string> Fallback = new()
    {
        ['ɡ'] = "g", ['ħ'] = "h", ['ʕ'] = "ʔ", ['ɣ'] = "g", ['ˤ'] = "",
        ['v'] = "f", ['!'] = ".", ['?'] = ".", [';'] = ",", [':'] = ",", ['-'] = " "
    };

    private readonly InferenceSession _session;
    private readonly Dictionary<string, long[]> _phonemeIds;
    private readonly HashSet<string>? _trainedPhonemes;
    private readonly float[] _scales;
    private readonly bool _needsSpeakerId;
    private readonly EgyptianPhonemizer? _phonemizer;

    public int SampleRate { get; }
    public string PhonemizerVersion { get; } = string.Empty;
    public bool UsesVowels => _phonemizer != null;
    public string ModelPath { get; }

    public PiperVoice(string onnxPath, string? configPath = null)
    {
        ModelPath = onnxPath;
        configPath ??= onnxPath + ".json";
        if (!File.Exists(onnxPath) || !File.Exists(configPath))
            throw new FileNotFoundException($"Piper voice needs both '{onnxPath}' and '{configPath}'.");

        using var config = JsonDocument.Parse(File.ReadAllText(configPath));
        var root = config.RootElement;

        _phonemeIds = root.GetProperty("phoneme_id_map").EnumerateObject()
            .ToDictionary(p => p.Name, p => p.Value.EnumerateArray().Select(v => (long)v.GetInt32()).ToArray());

        // Guard against symbols present in phoneme_id_map with 0 or near-zero training occurrences (e.g. '!' = 0, '?' = 7, 'v' = 0),
        // which would otherwise select random uninitialized VITS embeddings and slur adjacent words.
        if (root.TryGetProperty("phoneme_counts", out var countsProp) && countsProp.ValueKind == JsonValueKind.Object)
        {
            _trainedPhonemes = countsProp.EnumerateObject()
                .Where(p => p.Value.TryGetInt32(out var count) && count >= 25)
                .Select(p => p.Name)
                .ToHashSet(StringComparer.Ordinal);
        }

        SampleRate = root.TryGetProperty("audio", out var audio) && audio.TryGetProperty("sample_rate", out var sr) ? sr.GetInt32() : 22050;

        float Scale(string name, float fallback) =>
            root.TryGetProperty("inference", out var inf) && inf.TryGetProperty(name, out var v) ? v.GetSingle() : fallback;

        // Clamp noise_w <= 0.50f and noise_scale <= 0.50f to prevent VITS stochastic duration jitter / stuttering,
        // and apply a slightly calmer articulation pace (* 1.05f) so multi-word answers are crisp and unhurried.
        float noiseScale = Math.Min(Scale("noise_scale", 0.5f), 0.50f);
        float lengthScale = Scale("length_scale", 1.0f) * 1.05f;
        float noiseW = Math.Min(Scale("noise_w", 0.45f), 0.45f);
        _scales = [noiseScale, lengthScale, noiseW];

        _needsSpeakerId = root.TryGetProperty("num_speakers", out var speakers) && speakers.GetInt32() > 1;

        if (root.TryGetProperty("egyptian_phonemizer", out var phonemizerProp))
        {
            var ver = phonemizerProp.GetString() ?? string.Empty;
            if (ver is EgyptianPhonemizer.Version or EgyptianPhonemizer.LegacyVersion)
            {
                var tashkeelDir = Path.Combine(Path.GetDirectoryName(Path.GetFullPath(onnxPath))!, "tashkeel");
                if (!File.Exists(Path.Combine(tashkeelDir, "model.onnx")))
                    throw new FileNotFoundException($"This voice needs the diacritizer in '{tashkeelDir}' (model.onnx + 3 json files from the training zip).");
                PhonemizerVersion = ver;
                _phonemizer = new EgyptianPhonemizer(tashkeelDir, ver);
            }
        }

        var options = new SessionOptions
        {
            GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
            ExecutionMode = ExecutionMode.ORT_SEQUENTIAL
        };
        // Only 2 threads needed: synthesizes a full sentence in ~80ms with negligible CPU impact
        options.IntraOpNumThreads = Math.Clamp(Environment.ProcessorCount / 4, 1, 2);
        options.InterOpNumThreads = 1;
        _session = new InferenceSession(onnxPath, options);
    }

    /// <summary>Speech for the text as 16-bit PCM mono WAV bytes (empty when nothing speakable is left).</summary>
    public byte[] SynthesizeWav(string text, float speed = 1.0f)
    {
        var pcm = new List<short>();
        var pause = new short[SampleRate / 5]; // ~200 ms natural breath pause between clauses
        int fadeSamples = SampleRate / 100;    // 10 ms anti-click fade envelope per segment

        foreach (var sentence in SplitSentences(text))
        {
            var ids = ToPhonemeIds(sentence);
            if (ids.Length <= 3)
                continue;

            var samples = Run(ids, speed);
            if (samples.Length == 0)
                continue;

            ApplyAntiClickEnvelope(samples, fadeSamples);

            if (pcm.Count > 0)
                pcm.AddRange(pause);

            foreach (var s in samples)
                pcm.Add((short)Math.Clamp(s * 32767f, short.MinValue, short.MaxValue));
        }

        return pcm.Count == 0 ? [] : ToWav(pcm, SampleRate);
    }

    private static void ApplyAntiClickEnvelope(float[] samples, int fadeSamples)
    {
        int n = Math.Min(fadeSamples, samples.Length / 4);
        for (int i = 0; i < n; i++)
        {
            float gain = (float)i / n;
            samples[i] *= gain;
            samples[samples.Length - 1 - i] *= gain;
        }
    }

    private float[] Run(long[] ids, float speed)
    {
        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("input", new DenseTensor<long>(ids, [1, ids.Length])),
            NamedOnnxValue.CreateFromTensor("input_lengths", new DenseTensor<long>(new long[] { ids.Length }, [1])),
            NamedOnnxValue.CreateFromTensor("scales", new DenseTensor<float>(new[] { _scales[0], _scales[1] / Math.Max(0.5f, speed), _scales[2] }, [3]))
        };
        if (_needsSpeakerId)
            inputs.Add(NamedOnnxValue.CreateFromTensor("sid", new DenseTensor<long>(new long[] { 0 }, [1])));

        using var results = _session.Run(inputs);
        return results.First().AsEnumerable<float>().ToArray();
    }

    private bool IsUsablePhoneme(string symbol) =>
        _phonemeIds.ContainsKey(symbol) && (_trainedPhonemes == null || _trainedPhonemes.Contains(symbol));

    /// <summary>Arabic text -> Egyptian IPA -> Piper ids: ^ _ (symbol _)* $</summary>
    private long[] ToPhonemeIds(string text)
    {
        var ipa = new StringBuilder();
        IEnumerable<string> symbolGroups = _phonemizer != null
            ? [_phonemizer.ToIpa(text)]
            : EgyptianPhonemizer.NormalizeLikeTrainingData(text).Select(ch => char.IsAscii(ch) && char.IsLetter(ch)
                ? char.ToLowerInvariant(ch).ToString()
                : EgyptianIpa.GetValueOrDefault(ch, ""));

        foreach (var symbols in symbolGroups)
        {
            foreach (var s in symbols)
            {
                var str = s.ToString();
                string symbol = IsUsablePhoneme(str)
                    ? str
                    : Fallback.TryGetValue(s, out var fb) && (fb.Length == 0 || IsUsablePhoneme(fb))
                        ? fb
                        : "";
                ipa.Append(symbol);
            }
        }

        var cleaned = string.Join(' ', ipa.ToString().Split(' ', StringSplitOptions.RemoveEmptyEntries)).Normalize(NormalizationForm.FormD);
        // Ensure every clause ends cleanly on a trained terminal boundary ('.') so VITS never trails off mid-vowel
        if (cleaned.Length > 0 && cleaned[^1] is not ('.' or ',' or '?' or '!') && IsUsablePhoneme("."))
            cleaned += ".";

        var ids = new List<long>();
        ids.AddRange(_phonemeIds["^"]);
        ids.AddRange(_phonemeIds["_"]);
        foreach (var ch in cleaned)
        {
            var key = ch.ToString();
            if (IsUsablePhoneme(key) && _phonemeIds.TryGetValue(key, out var id))
            {
                ids.AddRange(id);
                ids.AddRange(_phonemeIds["_"]);
            }
        }
        ids.AddRange(_phonemeIds["$"]);
        return ids.ToArray();
    }

    private static IEnumerable<string> SplitSentences(string text)
    {
        var current = new StringBuilder();
        for (int i = 0; i < text.Length; i++)
        {
            char ch = text[i];
            current.Append(ch);

            bool hardEnd = ch is '.' or '؟' or '?' or '!' or '\n';
            // Only split at a comma/colon when BOTH clauses are substantial (>= 55 chars before AND >= 25 chars remaining),
            // so VITS never receives a tiny 1-2 word orphan fragment whose duration/energy collapses.
            bool softClauseSplit = ch is '،' or ',' or ':' &&
                                   current.Length >= 55 &&
                                   CountRemainingNonSpace(text, i + 1) >= 25;

            if (hardEnd || softClauseSplit)
            {
                var trimmed = current.ToString().Trim();
                if (trimmed.Length > 0) yield return trimmed;
                current.Clear();
            }
        }
        var rest = current.ToString().Trim();
        if (rest.Length > 0) yield return rest;
    }

    private static int CountRemainingNonSpace(string text, int startIndex)
    {
        int count = 0;
        for (int i = startIndex; i < text.Length; i++)
        {
            if (text[i] is '.' or '؟' or '?' or '!' or '\n')
                break;
            if (!char.IsWhiteSpace(text[i]))
                count++;
        }
        return count;
    }

    private static byte[] ToWav(List<short> pcm, int sampleRate)
    {
        using var ms = new MemoryStream(44 + pcm.Count * 2);
        using var w = new BinaryWriter(ms);
        w.Write("RIFF"u8); w.Write(36 + pcm.Count * 2); w.Write("WAVE"u8);
        w.Write("fmt "u8); w.Write(16); w.Write((short)1); w.Write((short)1);
        w.Write(sampleRate); w.Write(sampleRate * 2); w.Write((short)2); w.Write((short)16);
        w.Write("data"u8); w.Write(pcm.Count * 2);
        foreach (var s in pcm) w.Write(s);
        w.Flush();
        return ms.ToArray();
    }

    public void Dispose()
    {
        _session.Dispose();
        _phonemizer?.Dispose();
    }
}
